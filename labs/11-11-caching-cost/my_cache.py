# Lesson 11/11 Caching, Rate Limiting & Cost: a cost calculator, an exact (hash) cache with TTL + LRU, a semantic cache
# with a scope key, a token-bucket rate limiter, and budget thresholds.
# Run: python labs/11-11-caching-cost/my_cache.py      (self-checks are pure Python with fake clocks/embeddings)
# The "Use it" run (experiment.py) measures Ollama's prefix cache, puts YOUR exact cache in front of the 11/10 eval,
# sweeps YOUR semantic cache's threshold with real BGE embeddings, and replays a runaway agent through YOUR limiter.
import hashlib
import json
from collections import OrderedDict

# Illustrative $ per 1M tokens. Real prices change: always read the provider's pricing page.
PRICES = {
    "frontier": {"input": 3.00, "cached_input": 0.30, "output": 15.00},
    "mini":     {"input": 0.25, "cached_input": 0.025, "output": 1.25},
}

# ---------------------------------------------------------------------------
# Your TODOs
# ---------------------------------------------------------------------------

def cost_usd(model, input_tokens, output_tokens, cached_tokens=0):
    # TODO 1: dollar cost of ONE call. cached_tokens is the part of input_tokens served from the prefix cache.
    #   uncached = input_tokens - cached_tokens, billed at "input"; cached at "cached_input"; output at "output".
    #   All prices are per 1,000,000 tokens. Unknown model -> raise KeyError (never silently bill $0).
    #   cached_tokens > input_tokens -> raise ValueError (a logging bug, not a discount).
    if model not in PRICES:
        raise KeyError(f"Unknown model: {model}")
    if cached_tokens > input_tokens:
        raise ValueError(f"cached_tokens ({cached_tokens}) cannot exceed input_tokens ({input_tokens})")
    return (((input_tokens - cached_tokens) * PRICES[model]["input"]) + (cached_tokens * PRICES[model]["cached_input"]) + (output_tokens * PRICES[model]["output"])) / 1000000


class ExactCache:
    def __init__(self, max_size=1000, ttl_seconds=3600):
        self.data = OrderedDict()      # key -> (value, stored_at)
        self.max_size = max_size
        self.ttl = ttl_seconds
        self.hits = 0
        self.misses = 0

    @staticmethod
    def key(model, messages, **params):
        # TODO 2a: a stable key for the WHOLE request: sha256 hex of json.dumps({"model", "messages", "params"},
        #   sort_keys=True). Same request -> same key regardless of dict order; any change to the model, ANY message
        #   (system prompt, history), or any param (temperature, tools) -> a different key.
        request = {"model":model, "messages": messages, "params": params}
        request_json = json.dumps(request, sort_keys= True)
        request_bytes = request_json.encode("utf-8")
        cache_key = hashlib.sha256(request_bytes).hexdigest()
        return cache_key



    def get(self, key, now):
        # TODO 2b: return the cached value or None. Count hits/misses.
        #   Expired (now - stored_at >= ttl) -> delete it, count a miss, return None.
        #   A hit makes the entry most-recently-used (OrderedDict.move_to_end).
        if key not in self.data:
            self.misses+=1
            return None
        if now - self.data[key][1] >= self.ttl:
            self.misses+=1
            del self.data[key]
            return None
        self.hits+=1
        self.data.move_to_end(key=key)
        return self.data[key][0]



    def put(self, key, value, now):
        # TODO 2c: store (value, now) as most-recently-used. If over max_size, evict the LEAST recently used
        #   (OrderedDict.popitem(last=False)).
        self.data[key] = (value,now)
        self.data.move_to_end(key=key)
        if len(self.data) > self.max_size:
            self.data.popitem(last=False) 
        


class SemanticCache:
    def __init__(self, embed, threshold=0.9, scope_fn=None):
        # embed(text) -> list of floats (not necessarily unit length). scope_fn(text) -> hashable or None.
        self.embed = embed
        self.threshold = threshold
        self.scope_fn = scope_fn
        self.entries = []              # list of (scope, unit_vector, query, response)

    def put(self, query, response):
        # TODO 3a: embed the query, normalize it to unit length, store it with its scope (scope_fn(query) if scope_fn else None).
        vector = self.embed(query)
        magnitude = sum(x * x for x in vector) ** 0.5
        if magnitude != 0:
            normalized_vector = [x / magnitude for x in vector]
        else:
            normalized_vector = vector
        scope = self.scope_fn(query) if self.scope_fn else None
        self.entries.append((scope, normalized_vector, query, response))
            

    def get(self, query):
        # TODO 3b: return (response, similarity, cached_query) for the MOST similar stored entry whose scope equals this
        #   query's scope AND whose cosine similarity >= threshold. Otherwise None.
        #   Cosine of two unit vectors = their dot product.
        #   Why the scope? "revenue in fiscal 2023" vs "... 2024" differ by ONE token, so their embeddings are nearly
        #   identical. A threshold can't separate them; an exact match on (company, year, metric) can.
        query_vector = self.embed(query)
        magnitude = sum(x * x for x in query_vector) ** 0.5
        if magnitude == 0:
            return None
        normalized_vector = [x / magnitude for x in query_vector]
        query_scope = self.scope_fn(query) if self.scope_fn else None
        best_similarity = float("-inf")
        best_match = None
        for scope, cached_vector, cached_query, response in self.entries:
            if scope != query_scope:
                continue
            similarity = sum(a * b for a, b in zip(normalized_vector, cached_vector))
            if similarity > best_similarity:
                best_similarity = similarity
                best_match = (response, similarity, cached_query)
        if best_similarity >= self.threshold:
            return best_match
        return None

            


class TokenBucket:
    def __init__(self, capacity, refill_per_sec, now=0.0):
        self.capacity = capacity
        self.rate = refill_per_sec
        self.tokens = float(capacity)  # starts full: bursts are allowed
        self.last = now

    def allow(self, cost, now):
        # TODO 4: first refill: tokens = min(capacity, tokens + (now - last) * rate); last = now.
        #   If tokens >= cost: spend them and return True. Otherwise return False and spend NOTHING.
        #   (cost can be 1 per request, or the request's estimated token count.)
        elapsed = now - self.last
        self.last = now
        self.tokens = min(self.capacity, self.tokens + elapsed * self.rate)
        if self.tokens>= cost:
            self.tokens-= cost
            return True
        else:
            return False



def budget_action(spent, budget):
    # TODO 5: the circuit breaker. fraction = spent / budget.
    #   < 0.70 -> "ok";  >= 0.70 -> "warn" (alert someone);  >= 0.85 -> "throttle" (cheap model only);
    #   >= 0.95 -> "stop" (reject new calls, serve cache only).  budget <= 0 -> "stop".
    if budget <= 0:
        return "stop"
    fraction = spent / budget
    if fraction >= 0.95:
        return "stop"
    elif fraction >=0.85:
        return "throttle"
    elif fraction >=0.70:
        return "warn"
    else:
        return "ok"
        



# ---------------------------------------------------------------------------
# Self-checks. Don't edit below.
# ---------------------------------------------------------------------------

def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + (f"   ({detail})" if detail and not cond else ""))
    return cond


def close(a, b, tol=1e-9):
    return abs(a - b) < tol


if __name__ == "__main__":
    ok = []

    def t(name, fn):
        try:
            cond, detail = fn()
        except Exception as e:  # an unfinished TODO returns None; report it instead of crashing
            cond, detail = False, f"{type(e).__name__}: {e}"
        ok.append(check(name, bool(cond), str(detail)))

    # 1 cost
    t("1 checkpoint (a): 1,700 in + 300 out on frontier = $0.0096", lambda: (close(cost_usd("frontier", 1700, 300), 0.0096), cost_usd("frontier", 1700, 300)))
    t("1 with 1,500 cached: $0.00555", lambda: (close(cost_usd("frontier", 1700, 300, cached_tokens=1500), 0.00555), cost_usd("frontier", 1700, 300, 1500)))
    t("1 mini is 12x cheaper on the same call", lambda: (close(cost_usd("frontier", 1700, 300) / cost_usd("mini", 1700, 300), 12.0, 1e-6), ""))

    def unknown():
        try:
            cost_usd("gpt-9", 10, 10)
        except KeyError:
            return True, ""
        return False, "no KeyError"
    t("1 unknown model raises KeyError", unknown)

    def overcache():
        try:
            cost_usd("mini", 100, 10, cached_tokens=200)
        except ValueError:
            return True, ""
        return False, "no ValueError"
    t("1 cached > input raises ValueError", overcache)

    # 2 exact cache
    sys_a = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Revenue FY2024?"}]
    sys_b = [{"role": "system", "content": "Be thorough."}, {"role": "user", "content": "Revenue FY2024?"}]
    K = ExactCache.key
    t("2a same request -> same key, even with params in a different order",
      lambda: (K("m", sys_a, temperature=0, top_p=1) == K("m", sys_a, top_p=1, temperature=0) and len(K("m", sys_a)) == 64, K("m", sys_a)))
    t("2a different system prompt / model / temperature -> different keys",
      lambda: (len({K("m", sys_a), K("m", sys_b), K("m2", sys_a), K("m", sys_a, temperature=0.8)}) == 4, ""))

    def ttl():
        c = ExactCache(ttl_seconds=10)
        k = K("m", sys_a)
        first = c.get(k, now=0)
        c.put(k, "1,284", now=0)
        hit = c.get(k, now=9.9)
        stale = c.get(k, now=10.0)
        return first is None and hit == "1,284" and stale is None and c.hits == 1 and c.misses == 2 and k not in c.data, (first, hit, stale, c.hits, c.misses)
    t("2b miss, hit, then expired at ttl (and deleted)", ttl)

    def lru():
        c = ExactCache(max_size=2)
        c.put("a", 1, 0); c.put("b", 2, 0)
        c.get("a", 1)            # a is now most recent
        c.put("c", 3, 2)         # evicts b, not a
        return list(c.data) == ["a", "c"], list(c.data)
    t("2c LRU: a recent hit protects an entry from eviction", lru)

    def overwrite():
        c = ExactCache(max_size=2)
        c.put("a", 1, 0); c.put("a", 2, 5)
        return len(c.data) == 1 and c.get("a", 6) == 2, dict(c.data)
    t("2c put on an existing key overwrites (no duplicates)", overwrite)

    # 3 semantic cache (fake embeddings: word counts over a tiny vocabulary)
    SYN = {"sales": "revenue"}
    VOCAB = ["what", "was", "how", "much", "revenue", "income", "halcyon", "vantor", "2023", "2024"]
    def fake_embed(text):
        words = [SYN.get(w, w) for w in text.lower().replace("?", "").split()]
        return [float(words.count(v)) for v in VOCAB]

    def scope(text):
        s = text.lower()
        co = "halcyon" if "halcyon" in s else "vantor" if "vantor" in s else None
        year = "2023" if "2023" in s else "2024" if "2024" in s else None
        return (co, year)

    def sem_basic():
        c = SemanticCache(fake_embed, threshold=0.55)
        c.put("What was Halcyon revenue 2024?", "$1,284M")
        hit = c.get("How much Halcyon sales 2024?")
        miss = c.get("Vantor income")
        return hit is not None and hit[0] == "$1,284M" and close(hit[1], 0.6, 1e-6) and miss is None, (hit, miss)
    t("3 paraphrase hits (returns response, similarity, cached query); unrelated misses", sem_basic)

    def sem_trap():
        c = SemanticCache(fake_embed, threshold=0.55)
        c.put("What was Halcyon revenue 2023?", "$1,061M")
        trap = c.get("What was Halcyon revenue 2024?")
        return trap is not None and trap[0] == "$1,061M" and close(trap[1], 0.8, 1e-6), trap
    t("3 WITHOUT a scope: the 2024 question gets the cached 2023 answer at sim 0.8 (paraphrase was only 0.6)", sem_trap)

    def sem_scoped():
        c = SemanticCache(fake_embed, threshold=0.55, scope_fn=scope)
        c.put("What was Halcyon revenue 2023?", "$1,061M")
        c.put("What was Halcyon revenue 2024?", "$1,284M")
        a = c.get("How much Halcyon sales 2024?")
        b = c.get("What was Vantor revenue 2024?")
        return a is not None and a[0] == "$1,284M" and b is None, (a, b)
    t("3 WITH a scope: right year served; other company never matches", sem_scoped)

    def sem_best():
        c = SemanticCache(lambda s: [1.0, 0.0] if s == "q1" else [0.9, 0.1] if s == "q2" else [0.95, 0.05], threshold=0.5)
        c.put("q2", "second"); c.put("q1", "first")
        r = c.get("q3")
        return r is not None and r[0] == "first" and r[2] == "q1", r
    t("3 returns the MOST similar entry, not the first above threshold", sem_best)

    t("3 unnormalized vectors still give cosine (length must not matter)",
      lambda: ((lambda c: (c.put("x", "X"), c.get("y"))[1])(SemanticCache(lambda s: [10.0, 0.0] if s == "x" else [0.5, 0.0], threshold=0.99)) is not None, ""))

    # 4 token bucket
    def burst():
        b = TokenBucket(capacity=5, refill_per_sec=1.0, now=0)
        res = [b.allow(1, now=0) for _ in range(7)]
        return res == [True] * 5 + [False] * 2, res
    t("4 starts full: a burst of 5 passes, the 6th and 7th are rejected", burst)

    def refill():
        b = TokenBucket(capacity=5, refill_per_sec=1.0, now=0)
        for _ in range(5):
            b.allow(1, now=0)
        r1 = b.allow(1, now=0.5)   # only 0.5 refilled
        r2 = b.allow(1, now=1.0)   # 1.0 refilled now
        return (r1, r2) == (False, True), (r1, r2, b.tokens)
    t("4 refills continuously: 0.5 s -> not yet, 1.0 s -> one more", refill)

    def cap():
        b = TokenBucket(capacity=5, refill_per_sec=1.0, now=0)
        spent = b.allow(5, now=0)
        b.allow(0, now=1000)       # long idle: refills to capacity, not 1000
        return spent is True and close(b.tokens, 5.0), (spent, b.tokens)
    t("4 never refills above capacity", cap)

    def nospend():
        b = TokenBucket(capacity=10, refill_per_sec=0.0, now=0)
        b.allow(4, now=0)
        denied = b.allow(8, now=0)
        return denied is False and close(b.tokens, 6.0), (denied, b.tokens)
    t("4 a rejected request spends nothing (token-cost requests)", nospend)

    # 5 budget
    t("5 thresholds", lambda: ([budget_action(s, 100) for s in (0, 69.9, 70, 84.9, 85, 94.9, 95, 120)] ==
                                ["ok", "ok", "warn", "warn", "throttle", "throttle", "stop", "stop"],
                                [budget_action(s, 100) for s in (0, 69.9, 70, 84.9, 85, 94.9, 95, 120)]))
    t("5 zero budget -> stop", lambda: (budget_action(0, 0) == "stop", budget_action(0, 0)))

    print(f"\n{sum(ok)}/{len(ok)} checks passed")
