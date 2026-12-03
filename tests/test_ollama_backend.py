"""No-network tests for the genuinely local LLM transport."""

from __future__ import annotations

from io import BytesIO
import json
import unittest
from unittest.mock import patch

from lanthia.ollama import OllamaBackend


class BackendTests(unittest.TestCase):
    def test_ready_and_json_response(self):
        seen = []

        def fake_urlopen(request, timeout):
            seen.append(request)
            if request.full_url.endswith("/api/tags"):
                data = {"models": [{"name": "qwen2.5:3b"}]}
            else:
                data = {"message": {"content": json.dumps({
                    "action": "finish", "reason": "Looks good", "issues": [],
                    "target_clusters": [], "suggested_resolution": None,
                })}, "prompt_eval_count": 12, "eval_count": 8,
                        "total_duration": 2300000000}
            return BytesIO(json.dumps(data).encode())

        backend = OllamaBackend(verbose=False)
        with patch("lanthia.ollama.urlopen", side_effect=fake_urlopen):
            backend.check_ready()
            result = backend.respond("evaluator", "Check evidence", {"example": 3})
        self.assertFalse(backend.demo_mode)
        self.assertEqual(result["action"], "finish")
        self.assertEqual(backend.calls[0]["generation_tokens"], 8)
        self.assertEqual(len(seen), 2)
        body = json.loads(seen[-1].data)
        self.assertEqual(body["model"], "qwen2.5:3b")
        self.assertFalse(body["stream"])
        self.assertEqual(body["format"]["properties"]["action"]["type"], "string")
        self.assertEqual(body["messages"][1]["role"], "user")

    def test_missing_local_model_has_helpful_message(self):
        with patch("lanthia.ollama.urlopen", return_value=BytesIO(b'{"models": []}')):
            with self.assertRaisesRegex(RuntimeError, "ollama pull qwen2.5:3b"):
                OllamaBackend(verbose=False).check_ready()

    def test_unknown_role_cannot_call_local_model(self):
        with self.assertRaisesRegex(ValueError, "Unknown LANTHIA agent role"):
            OllamaBackend(verbose=False).respond("invented", "", {})


if __name__ == "__main__":
    unittest.main()


def test_singleton_schema_does_not_contaminate_other_string_fields():
    backend=OllamaBackend(verbose=False)
    payload={'clusters':[{'cluster_id':'target'}], 'allowed_labels':['B cell','T cell']}
    with patch.object(backend,'_request',return_value={'message':{'content':json.dumps({'annotations':[{'cluster_id':'target','lineage':'Lymphoid','label':'B cell','supporting_genes':['CD79A'],'rationale':'B lineage','confidence':'high'}]})}}) as request:
        backend.respond('annotator','test',payload)
        schema=request.call_args.args[1]['format']['properties']['annotations']
        assert schema['minItems']==schema['maxItems']==1
        props=schema['items']['properties']
        assert props['label']['enum']==['B cell','T cell','Unassigned']
        assert props['cluster_id']['enum']==['target']
        assert 'enum' not in props['rationale']
        assert 'enum' not in props['supporting_genes']['items']


def test_truncated_response_retries_and_recovers():
    backend = OllamaBackend(verbose=False)
    payload = {'clusters':[{'cluster_id':'target','markers':[{'gene':'CD79A'}]}], 'allowed_labels':['B cell']}
    valid = {'annotations':[{'cluster_id':'target','lineage':'Lymphoid','label':'B cell','supporting_genes':['CD79A'],'rationale':'B lineage','confidence':'high'}]}
    with patch.object(backend, '_request', side_effect=[{'message':{'content':'{"annotations": ['}, 'done_reason':'length'}, {'message':{'content':json.dumps(valid)}}]) as req:
        assert backend.respond('annotator','test',payload) == valid
        assert req.call_count == 2
        assert req.call_args.args[1]['options']['num_predict'] == 768
        assert len(backend.failures) == 1
        assert backend.calls[-1]['status'] == 'ok'


def test_repeated_invalid_output_abstains_without_inventing_label():
    backend = OllamaBackend(verbose=False, max_attempts=2)
    payload = {'clusters':[{'cluster_id':'target','markers':[{'gene':'CD79A'}]}]}
    with patch.object(backend, '_request', return_value={'message':{'content':'{"annotations": ['}}) as req:
        result = backend.respond('annotator','test',payload)
        assert result['technical_failure']
        assert result['annotations'][0]['label'] == 'Unassigned'
        assert req.call_count == 2
        assert len(backend.failures) == 2


def test_hypothesis_schema_retry_and_gene_validation():
    backend=OllamaBackend(verbose=False)
    payload={'candidate':'A','observed_markers':[{'gene':'G1'}]}
    response={'verdict':'partial','supporting_genes':['G1'],'conflicting_genes':[],
              'tests':[{'gene':'G2','direction':'enriched'}], 'rationale':'fixture'}
    bad={**response,'supporting_genes':['invented']}
    with patch.object(backend,'_request',side_effect=[{'message':{'content':json.dumps(bad)}}, {'message':{'content':json.dumps(response)}}]) as request:
        assert backend.respond('hypothesis','test',payload)==response
        assert request.call_count==2
        schema=request.call_args.args[1]['format']
        assert schema['properties']['supporting_genes']['items']['enum']==['G1']
        assert schema['properties']['tests']['maxItems']==4
        assert request.call_args.args[1]['options']['num_predict']==768
    assert len(backend.failures)==1


def test_hypothesis_retry_exhaustion_is_technical_failure():
    backend=OllamaBackend(verbose=False,max_attempts=2)
    with patch.object(backend,'_request',return_value={'message':{'content':'{"verdict":'}, 'done_reason':'length'}):
        out=backend.respond('hypothesis','test',{'candidate':'A','observed_markers':[]})
    assert out['technical_failure'] is True
    assert len(backend.failures)==2


def test_blind_program_transport_does_not_retry_on_unknown_symbols():
    backend=OllamaBackend(verbose=False)
    valid={'core':['A','invented'],'checks':[],'against':[]}
    with patch.object(backend,'_request',return_value={'message':{'content':json.dumps(valid)}}) as req:
        assert backend.respond('blind_program','test',{'candidate':'A','available_genes':['A']})==valid
        assert req.call_count==1
        assert req.call_args.args[1]['format']['properties']['core']['maxItems']==6


def test_blind_program_transport_repeated_malformed_abstains():
    backend=OllamaBackend(verbose=False,max_attempts=2)
    with patch.object(backend,'_request',return_value={'message':{'content':'{"core": ['}}) as req:
        assert backend.respond('blind_program','test',{})['technical_failure']
        assert req.call_count==2
