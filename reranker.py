from sentence_transformers.cross_encoder import CrossEncoder
import time

class ReRanker:
    def __init__(self, model_name='cross-encoder/ms-marco-MiniLM-L-6-v2'):
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, candidates: list):
        # candidates: list of dicts {'text': ..., 'meta': ...}
        inputs = [[query, c['text']] for c in candidates]
        t0 = time.time()
        scores = self.model.predict(inputs)
        t1 = time.time()
        # return candidates sorted by score desc, and the latency
        scored = []
        for c, s in zip(candidates, scores):
            scored.append({'text': c['text'], 'meta': c.get('meta'), 'score': float(s)})
        scored = sorted(scored, key=lambda x: x['score'], reverse=True)
        return scored, (t1 - t0)
