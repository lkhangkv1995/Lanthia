import unittest

from lanthia.agents import AnnotatorAgent, EvaluatorAgent, normalize_annotations
from lanthia.schemas import AnalysisPlan


class StubBackend:
    demo_mode = False

    def __init__(self, response):
        self.response = response
        self.last_payload = None

    def respond(self, role, instructions, payload):
        self.last_payload = payload
        return self.response


class AgentTests(unittest.TestCase):
    def test_restricts_labels_and_preserves_unknown(self):
        raw = {"annotations": [
            {"cluster_id": "0", "label": "T-cell", "supporting_genes": ["CD3D"]},
            {"cluster_id": "1", "label": "CAF", "supporting_genes": ["DCN"]},
        ]}
        clusters = [{"cluster_id": "0"}, {"cluster_id": "1"}]
        ann, issues = normalize_annotations(raw, clusters, ["Immune", "CAF"])
        self.assertEqual([x.label for x in ann], ["Unassigned", "CAF"])
        self.assertTrue(any("prohibited" in x for x in issues))

    def test_missing_cluster_unassigned(self):
        ann, issues = normalize_annotations({"annotations": []}, [{"cluster_id": "7"}], None)
        self.assertEqual(ann[0].label, "Unassigned")
        self.assertTrue(any("Missing" in x for x in issues))

    def test_uncalled_batch_integration_blocked(self):
        agent = EvaluatorAgent(StubBackend({"action": "integrate_batch", "reason": "Try harmony"}))
        receiver = type("Receiver", (), {"qc": {}, "clusters": [], "batch_corrected": False,
                                           "resolution": 0.6})()
        decision = agent.evaluate(receiver, [], AnalysisPlan(batch_key="batch", batch_mode="review"),
                                  [], 0, 4, [])
        self.assertEqual(decision.action, "reannotate")
        self.assertTrue(any("not explicitly authorized" in issue for issue in decision.issues))

    def test_invalid_recluster_resolution_does_not_execute(self):
        agent = EvaluatorAgent(StubBackend({"action": "recluster", "suggested_resolution": 100}))
        receiver = type("Receiver", (), {"qc": {}, "clusters": [], "batch_corrected": False,
                                           "resolution": 0.6})()
        decision = agent.evaluate(receiver, [], AnalysisPlan(), [], 0, 4, [])
        self.assertEqual(decision.action, "reannotate")

    def test_evaluator_receives_cellwise_summary(self):
        backend = StubBackend({"action": "finish", "reason": "No action"})
        receiver = type("Receiver", (), {"qc": {}, "clusters": [], "batch_corrected": False,
                                           "resolution": 0.6})()
        EvaluatorAgent(backend).evaluate(receiver, [], AnalysisPlan(), [], 0, 4, [],
                                         {"n_reassigned": 12, "n_abstained": 2})
        self.assertEqual(backend.last_payload["cellwise_calibration"]["n_reassigned"], 12)

    def test_blind_reviewer_cannot_see_annotator_labels(self):
        class InspectBackend:
            demo_mode = False
            calls = []

            def respond(self, role, instructions, payload):
                self.calls.append((role, payload))
                if role == "evaluator_blind":
                    return {"annotations": [{"cluster_id": "0", "label": "B cell",
                                              "supporting_genes": ["CD79A"]}]}
                return {"action": "finish", "reason": "Independent review complete"}

        backend = InspectBackend()
        receiver = type("Receiver", (), {"qc": {}, "clusters": [{"cluster_id": "0",
                    "markers": [{"gene": "CD79A"}]}], "batch_corrected": False,
                    "resolution": 0.6})()
        from lanthia.schemas import Annotation
        evaluator = EvaluatorAgent(backend)
        evaluator.evaluate(receiver, [Annotation("0", "T cell")], AnalysisPlan(), [], 0, 2, [])
        self.assertEqual([r for r, _ in backend.calls], ["evaluator_blind", "evaluator"])
        self.assertNotIn("annotations", backend.calls[0][1])
        self.assertEqual(backend.calls[1][1]["blind_disagreements"][0]["independent_review"],
                         "B cell")

    def test_blind_evaluation_batches_and_main_review_is_compact(self):
        class Capture:
            demo_mode = False

            def __init__(self):
                self.calls = []

            def respond(self, role, instructions, payload):
                self.calls.append((role, payload))
                if role == "evaluator_blind":
                    return {"annotations": [{"cluster_id": c["cluster_id"],
                                              "label": "B cell", "supporting_genes": ["CD79A"]}
                                             for c in payload["clusters"]]}
                return {"action": "finish", "reason": "Done"}

        from lanthia.schemas import Annotation
        backend = Capture()
        clusters = [{"cluster_id": str(i), "markers": [{"gene": "CD79A"}] * 35}
                    for i in range(11)]
        receiver = type("Receiver", (), {"qc": {}, "clusters": clusters,
                                          "resolution": 0.6, "batch_corrected": False})()
        annotations = [Annotation(str(i), "B cell", rationale="Very long" * 200)
                       for i in range(11)]
        evaluator = EvaluatorAgent(backend)
        evaluator.evaluate(receiver, annotations, AnalysisPlan(), [], 0, 2, [])
        blind = [p for role, p in backend.calls if role == "evaluator_blind"]
        main = [p for role, p in backend.calls if role == "evaluator"]
        self.assertEqual([len(p["clusters"]) for p in blind], [1] * 11)
        self.assertEqual(len(main), 1)
        self.assertNotIn("rationale", main[0]["annotations"][0])
        self.assertLessEqual(len(main[0]["clusters"][0]["markers"]), 6)

    def test_annotator_compacts_markers_but_retains_original(self):
        backend = StubBackend({"annotations": [{"cluster_id": "0", "label": "T cell",
                                                 "supporting_genes": ["CD3D"]}]})
        source = [{"cluster_id": "0", "markers": [{"gene": "CD3D"}] +
                   [{"gene": f"GENE{i}"} for i in range(30)]}]
        agent = AnnotatorAgent(backend, n_prompt_markers=12)
        annotations, issues = agent.annotate(source, AnalysisPlan())
        self.assertEqual(annotations[0].label, "T cell")
        self.assertEqual(issues, [])
        self.assertEqual(len(backend.last_payload["clusters"][0]["markers"]), 12)
        self.assertEqual(len(source[0]["markers"]), 31)
        self.assertEqual(agent.raw_responses[0]["annotations"][0]["label"], "T cell")

    def test_recluster_requires_receiver_evidence(self):
        backend = StubBackend({"action": "recluster", "suggested_resolution": 0.9,
                               "target_clusters": ["0"], "reason": "Mixed markers"})
        receiver = type("Receiver", (), {"qc": {}, "clusters": [{"cluster_id": "0"}],
                                           "batch_corrected": False, "resolution": 0.6})()
        agent = EvaluatorAgent(backend)
        decision = agent.evaluate(receiver, [], AnalysisPlan(), [], 0, 4, [])
        self.assertEqual(decision.action, "reannotate")
        self.assertTrue(any("Reclustering blocked" in x for x in decision.issues))
        self.assertEqual(agent.raw_response["action"], "recluster")
        receiver.clusters[0]["heterogeneity_evidence"] = {"supported": True}
        self.assertEqual(agent.evaluate(receiver, [], AnalysisPlan(), [], 0, 4, []).action,
                         "recluster")


if __name__ == "__main__":
    unittest.main()

