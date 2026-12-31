import copy
import json
import math
import unittest
from dataclasses import replace
from unittest.mock import patch
from scholarlens.core.analysis import AnalysisConfig, estimate_grouped_request_tokens
from scholarlens.core.budget import estimate_request_tokens
from scholarlens.core.cross_paper import (CrossPaperConfig, CrossPaperPool, CrossPaperResponse, PaperCandidates,
    INSUFFICIENT_COMPARISON, build_cross_paper_messages, cross_paper_response_schema,
    estimate_cross_paper_tokens, render_cross_paper_response, validate_cross_paper_response,
    build_claim_verifications)
from scholarlens.core.generation import GenerationError
from scholarlens.compat_payload import build_chat_payload
from scholarlens.core.models import RetrievalResult
from scholarlens.core.verification import VerificationDecision, VerificationStatus

class ContractTests(unittest.TestCase):
    def setUp(self):
        self.evidence = (
            RetrievalResult(1, 'a', 'Owned A.pdf', 3, 'c1', 'Designed to use NLP. Simulated results.', .1),
            RetrievalResult(1, 'b', 'Owned B.pdf', 5, 'c2', 'Training accuracy increased.', .2),
            RetrievalResult(2, 'a', 'Owned A.pdf', 4, 'c3', 'Separate passage.', .3),
        )
        self.pool = CrossPaperPool('Compare methods', tuple(PaperCandidates(p, tuple(
            r for r in self.evidence if r.paper_id == p)) for p in ('b', 'a')), self.evidence)
        self.response = {'aspects': [{'aspect': 'Methods', 'sides': [
            {'paper_id': 'P2', 'claim': 'Designed to use NLP.', 'evidence': [
                {'evidence_id': 'E1', 'anchor': 'Designed to use NLP.'}]},
            {'paper_id': 'P1', 'claim': 'Training accuracy increased.', 'evidence': [
                {'evidence_id': 'E2', 'anchor': 'Training accuracy increased.'}]},
        ]}]}

    def render(self):
        return render_cross_paper_response(json.dumps(self.response), self.pool)

    def first(self):
        return self.response['aspects'][0]['sides'][0]

    def invalid(self):
        with self.assertRaisesRegex(GenerationError, 'structured-response validation error'):
            self.render()

    def test_valid_two_paper_response_and_selected_order(self):
        answer = self.render()
        self.assertEqual(answer, 'Methods\n\nPaper Owned B.pdf \\(b\\): Training accuracy increased. [E2]\n\n'
                         'Paper Owned A.pdf \\(a\\): Designed to use NLP. [E1]')

    def test_request_scoped_schema_constrains_paper_and_evidence_aliases(self):
        schema = cross_paper_response_schema(self.pool)
        paper_enum = schema["$defs"]["PaperSide"]["properties"]["paper_id"]["enum"]
        evidence_enum = schema["$defs"]["EvidenceRef"]["properties"]["evidence_id"]["enum"]
        self.assertEqual(paper_enum, ["P1", "P2"])
        self.assertEqual(evidence_enum, sorted({f"E{i}" for i in range(1, len(self.pool.evidence) + 1)}))
        self.assertIn("Canonical paper IDs remain application-side", build_cross_paper_messages(self.pool)[0]["content"])
        self.assertNotIn("P0", paper_enum)
        self.assertGreater(estimate_cross_paper_tokens(build_cross_paper_messages(self.pool), "test",
            response_schema=schema), estimate_cross_paper_tokens(build_cross_paper_messages(self.pool), "test"))
        empty = replace(self.pool, evidence=())
        empty_schema = cross_paper_response_schema(empty)
        self.assertEqual(empty_schema["$defs"]["PaperSide"]["properties"]["paper_id"]["enum"], ["P1", "P2"])
        self.assertNotIn("enum", empty_schema["$defs"]["EvidenceRef"]["properties"]["evidence_id"])

    def test_local_validation_still_rejects_p0_and_wrong_paper_evidence(self):
        self.response["aspects"][0]["sides"][0]["paper_id"] = "P0"
        self.invalid()

    def test_unknown_id(self):
        self.first()['evidence'][0]['evidence_id'] = 'E999'
        self.invalid()

    def test_wrong_paper(self):
        self.first()['evidence'][0] = {'evidence_id': 'E2', 'anchor': None}
        self.invalid()

    def test_duplicate_refs(self):
        self.first()['evidence'] *= 2
        self.invalid()

    def test_q3_style_missing_selected_side_becomes_explicit_insufficiency(self):
        # q3 returned P2 then P1, omitting selected P3 with no retained evidence.
        self.pool = replace(self.pool, papers=(*self.pool.papers, PaperCandidates('c', ())))
        response = validate_cross_paper_response(json.dumps(self.response), self.pool)
        sides = response.aspects[0].sides
        self.assertEqual([s.paper_id for s in sides], ['P2', 'P1', 'P3'])
        self.assertEqual(sides[-1].model_dump(), {'paper_id': 'P3', 'claim': None, 'evidence': []})
        self.assertEqual([s.model_dump() for s in sides[:-1]], self.response['aspects'][0]['sides'])
        self.assertIn('for Paper c is insufficient', self.render())

    def test_q6_style_missing_selected_side_preserves_generated_claims(self):
        # q6 returned P1 then P2, also omitting P3.
        self.pool = replace(self.pool, papers=(*self.pool.papers, PaperCandidates('c', ())))
        self.response['aspects'][0]['sides'].reverse()
        raw = json.dumps(self.response)
        validated = validate_cross_paper_response(raw, self.pool)
        self.assertEqual([s.paper_id for s in validated.aspects[0].sides], ['P1', 'P2', 'P3'])
        self.assertEqual([s.model_dump() for s in validated.aspects[0].sides[:-1]],
                         self.response['aspects'][0]['sides'])
        claims = build_claim_verifications(validated, self.pool)
        self.assertEqual(len(claims), 2)
        self.assertEqual({c.paper_id for c in claims}, {'a', 'b'})

    def test_missing_side_with_retained_evidence_still_gets_no_claim(self):
        extra = RetrievalResult(1, 'c', 'C.pdf', 1, 'c4', 'C reports a method.', .4)
        self.pool = replace(self.pool, papers=(*self.pool.papers, PaperCandidates('c', (extra,))),
                            evidence=(*self.pool.evidence, extra))
        response = validate_cross_paper_response(json.dumps(self.response), self.pool)
        self.assertEqual(response.aspects[0].sides[-1].model_dump(),
                         {'paper_id': 'P3', 'claim': None, 'evidence': []})

    def test_valid_explicit_insufficient_side_is_preserved(self):
        self.pool = replace(self.pool, papers=(*self.pool.papers, PaperCandidates('c', ())))
        self.response['aspects'][0]['sides'].append({'paper_id': 'P3', 'claim': None, 'evidence': []})
        response = validate_cross_paper_response(json.dumps(self.response), self.pool)
        self.assertEqual(response.model_dump(), self.response)

    def test_omission_normalization_is_per_aspect_and_idempotent(self):
        self.pool = replace(self.pool, papers=(*self.pool.papers, PaperCandidates('c', ()),
                                             PaperCandidates('d', ()), PaperCandidates('e', ())))
        self.response['aspects'].append(copy.deepcopy(self.response['aspects'][0]))
        response = validate_cross_paper_response(json.dumps(self.response), self.pool)
        for aspect in response.aspects:
            self.assertEqual([s.paper_id for s in aspect.sides], ['P2', 'P1', 'P3', 'P4', 'P5'])
            self.assertTrue(all(s.claim is None and s.evidence == [] for s in aspect.sides[2:]))
        self.assertEqual(validate_cross_paper_response(response.model_dump_json(), self.pool), response)

    def test_malformed_or_schema_invalid_output_is_not_padded(self):
        for raw in ('{', 'null', '{"aspects":[{"aspect":"x","sides":[]}]}',
                    '{"aspects":[{"aspect":"x","sides":[{"paper_id":"P1","claim":null,"evidence":[]}]}]}'):
            with self.subTest(raw=raw), self.assertRaises(GenerationError):
                validate_cross_paper_response(raw, self.pool)

    def test_duplicate_paper(self):
        self.response['aspects'][0]['sides'][1]['paper_id'] = 'P2'
        self.invalid()

    def test_unselected_paper(self):
        self.first()['paper_id'] = 'foreign'
        self.invalid()

    def test_exact_anchor_success(self):
        self.first()['evidence'][0]['anchor'] = 'use NLP.'
        self.assertIn('[E1]', self.render())

    def test_invalid_anchors(self):
        for anchor in ('designed to use NLP.', 'Designed ... NLP.', 'Separate passage.',
                       'Training accuracy increased.'):
            with self.subTest(anchor=anchor):
                self.first()['evidence'][0]['anchor'] = anchor
                self.invalid()

    def test_altered_hyphenation_anchor_rejected(self):
        self.evidence = (replace(self.evidence[0], text='Deter- mining retrieval quality.'),
                         *self.evidence[1:])
        self.pool = replace(self.pool, evidence=self.evidence)
        self.first()['evidence'][0]['anchor'] = 'Determining'
        self.invalid()

    def test_null_anchor_allowed(self):
        self.first()['evidence'][0]['anchor'] = None
        self.assertIn('[E1]', self.render())

    def test_prompt_requires_exact_optional_anchors_and_null_for_uncertainty(self):
        prompt = build_cross_paper_messages(self.pool)[0]['content']
        for requirement in ('Anchors are optional', 'exact contiguous substring',
                            'preserving extraction artifacts exactly', 'hyphenation',
                            'spacing', 'punctuation', 'capitalization', 'anchor=null',
                            'Never reconstruct, normalize, dehyphenate, or paraphrase'):
            self.assertIn(requirement, prompt)

    def test_prompt_allows_related_asymmetric_cross_paper_evidence(self):
        prompt = ' '.join(build_cross_paper_messages(self.pool)[0]['content'].split())
        for requirement in ('different terminology', 'need not directly agree or disagree',
                            'Evidence need not be symmetric',
                            'independently provide evidence',
                            "Each non-null claim must answer the question from that paper's own",
                            'do not infer a relationship the evidence does not support',
                            'fewer than two papers contain evidence that materially answers'):
            self.assertIn(requirement, prompt)

    def test_blank_anchor_rejected(self):
        for anchor in ('', ' \n '):
            self.first()['evidence'][0]['anchor'] = anchor
            self.invalid()

    def test_claim_without_evidence(self):
        self.first()['evidence'] = []
        self.invalid()

    def test_null_claim_with_evidence(self):
        self.first()['claim'] = None
        self.invalid()

    def test_blank_claim_and_aspect_rejected(self):
        original = copy.deepcopy(self.response)
        self.first()['claim'] = '  '
        self.invalid()
        self.response = original
        self.response['aspects'][0]['aspect'] = '  '
        self.invalid()

    def test_one_qualifying_and_one_one_sided_aspect(self):
        partial = copy.deepcopy(self.response['aspects'][0])
        partial['aspect'] = 'Evaluation'
        partial['sides'][0].update(claim=None, evidence=[])
        self.response['aspects'].append(partial)
        answer = self.render()
        self.assertIn('Paper Owned B.pdf \\(b\\): Training accuracy increased. [E2]', answer)
        self.assertIn('The supplied evidence for Paper Owned A.pdf \\(a\\) is insufficient to establish this aspect.', answer)

    def test_no_qualifying_aspect_exact_fallback(self):
        self.first().update(claim=None, evidence=[])
        self.assertEqual(self.render(), INSUFFICIENT_COMPARISON)
        self.response['aspects'] = []
        self.assertEqual(self.render(), INSUFFICIENT_COMPARISON)

    def test_extra_fields_at_every_level_rejected(self):
        original = copy.deepcopy(self.response)
        for level in ('root', 'aspect', 'side', 'ref'):
            self.response = copy.deepcopy(original)
            targets = {'root': self.response, 'aspect': self.response['aspects'][0],
                       'side': self.first(), 'ref': self.first()['evidence'][0]}
            targets[level]['summary'] = 'Invented summary'
            self.invalid()

    def test_strict_types_and_limits(self):
        original = copy.deepcopy(self.response)
        self.first()['claim'] = 123
        self.invalid()
        self.response = copy.deepcopy(original)
        self.response['aspects'] *= 4
        self.invalid()
        self.response = copy.deepcopy(original)
        self.first()['evidence'] *= 7
        self.invalid()
        self.response = copy.deepcopy(original)
        self.response['aspects'][0]['sides'] *= 3
        self.invalid()

    def test_inline_citations_cannot_bypass_refs(self):
        self.first()['claim'] = 'Invented citation [E999]'
        self.invalid()

    def test_markdown_in_claim_cannot_create_links(self):
        self.first()['claim'] = '[Fake provenance](https://example.invalid)'
        self.assertIn(r'\[Fake provenance\]\(https://example.invalid\)', self.render())

    def test_unsupported_paraphrase_can_pass_structural_validation(self):
        # Explicit limitation: exact anchors and paper ownership are not entailment.
        self.first()['claim'] = 'The system implements a transformer trained on a million records.'
        self.assertIn('implements a transformer', self.render())

    def test_schema_charged_at_message_rate_with_full_framing(self):
        messages = build_cross_paper_messages(self.pool)
        schema = CrossPaperResponse.model_json_schema()
        sizes = [math.ceil(len(json.dumps(build_chat_payload(messages, 'test', provider=p,
                 response_schema=schema)).encode()) / 6 * 1.6) for p in ('groq', 'ollama')]
        self.assertEqual(estimate_cross_paper_tokens(messages, 'test'), max(sizes))
        self.assertGreater(max(sizes), estimate_request_tokens(messages, 'test', schema=schema))

    def test_schema_adaptation_counted(self):
        schema = {'type': 'object', 'properties': {'x': {'const': 'x', 'pattern': 'x'}}}
        with patch.object(CrossPaperResponse, 'model_json_schema', return_value=schema):
            payload = build_chat_payload([], 'test', provider='groq', response_schema=schema)
            adapted = payload['response_format']['json_schema']['schema']
            self.assertEqual(adapted['properties']['x'], {'enum': ['x']})
            expected = max(math.ceil(len(json.dumps(build_chat_payload([], 'test', provider=p,
                response_schema=schema)).encode()) / 6 * 1.6) for p in ('groq', 'ollama'))
            self.assertEqual(estimate_cross_paper_tokens([], 'test'), expected)

    def test_historical_diagnostic_accounting_without_private_pdf_fixture(self):
        # Byte-sized stand-in for the historical E1-E4 request (old estimate 1850).
        # No copyrighted/local paper passages are stored in the test suite.
        messages = [{'role': 'user', 'content': ''}]
        base = len(json.dumps({'model': 'qwen/qwen3.8-27b', 'messages': messages,
                               'stream': False}, ensure_ascii=False).encode())
        messages[0]['content'] = 'x' * (8878 - base)
        self.assertEqual(estimate_request_tokens(messages, 'qwen/qwen3.8-27b'), 1850)
        self.assertEqual(estimate_request_tokens(messages, 'qwen/qwen3.8-27b',
                                               estimate_safety_factor=1.6), 2368)
        self.assertGreater(estimate_cross_paper_tokens(messages, 'qwen/qwen3.8-27b'), 2000)

    def test_individual_analysis_accounting_unchanged(self):
        messages, schema = [{'role': 'user', 'content': 'Test'}], {'type': 'object'}
        config = AnalysisConfig()
        expected = estimate_request_tokens(messages, 'test', schema=schema,
            estimated_bytes_per_token=6, schema_bytes_per_token=32, estimate_safety_factor=1.25)
        self.assertEqual(estimate_grouped_request_tokens(messages, schema, 'test', config), expected)

