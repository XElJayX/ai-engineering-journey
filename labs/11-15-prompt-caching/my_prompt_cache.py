# Lesson 11/15 Prompt Caching: a working model of Anthropic's prompt cache, plus two tools that keep it hitting.
# Lesson text: phases/11-llm-engineering/15-prompt-caching/docs/en.md
# Prices and rules below were checked against current Anthropic docs on 2026-12-02. The lesson file's table is older:
# its minimums (1024/2048), "1h write = 50% over baseline" and $15/M Opus price are out of date.
# Run the self-checks: python labs/11-15-prompt-caching/check_prompt_cache.py   (stdlib only, no LLM)
import hashlib
import re

# ---------------------------------------------------------------------------
# Given
# ---------------------------------------------------------------------------
# USD per million tokens. "read" = cache-read price as a multiple of the normal input price.
PRICES = {
    "claude-opus-5-5": {"in": 4.00, "out": 20.00, "read": 0.05},
    "claude-sonnet-5-5": {"in": 2.00, "out": 10.00, "read": 0.05},
    "claude-haiku-5-5": {"in": 0.10, "out": 0.50, "read": 0.10},  # prompts up to 100K tokens
}
WRITE_MULT = {"5m": 1.25, "1h": 2.0}   # cache-write price as a multiple of the normal input price
TTL_SECONDS = {"5m": 300, "1h": 3600}
LOOKBACK = 20                          # a breakpoint checks its own position and the 19 positions before it
MIN_TOKENS = 512                       # minimum cacheable prefix on the newest models; shorter = silently not cached

VOLATILE = {                           # things that change between requests and must never sit above a breakpoint
    "timestamp": re.compile(r"\b\d{1,2}:\d{2}:\d{2}\b"),
    "uuid": re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I),
}

# Shapes used everywhere below
#   block       one content block of the rendered prompt, in render order (tools -> system -> messages):
#               {"text": "...", "tokens": 1500}
#   breakpoints list of block indexes that carry cache_control, e.g. [0, 1]
#   usage       what the API returns on every response:
#               {"input_tokens": .., "cache_creation_input_tokens": .., "cache_read_input_tokens": ..}
#               input_tokens is ONLY the uncached remainder. Whole prompt = the sum of the three.


# ---------------------------------------------------------------------------
# Your TODOs
# ---------------------------------------------------------------------------
def request_cost(usage, model, ttl="5m", output_tokens=0):
    # TODO 1: the dollar cost of ONE request from its usage dict.
    #   uncached input  at PRICES[model]["in"]
    #   cache writes    at PRICES[model]["in"] * WRITE_MULT[ttl]
    #   cache reads     at PRICES[model]["in"] * PRICES[model]["read"]
    #   output          at PRICES[model]["out"]
    # Prices are per MILLION tokens.
    uncached_price = (PRICES[model]["in"] * usage["input_tokens"])/1000000
    cached_write = (PRICES[model]["in"] * WRITE_MULT[ttl] * usage["cache_creation_input_tokens"])/1000000
    cached_read = (PRICES[model]["read"] * PRICES[model]["in"] * usage["cache_read_input_tokens"])/1000000
    output_price = (PRICES[model]["out"] * output_tokens)/1000000

    return uncached_price + cached_read + cached_write + output_price
    


def break_even_n(write_mult, read_mult, max_n=1000):
    # TODO 2: the smallest N (number of requests sharing one prefix of P tokens.    , all while the cache is alive)
    # where caching is strictly cheaper than not caching:
    #     write_mult*P + read_mult*P*(N-1)   <   N*P
    # Return None if no N up to max_n works.
    for i in range(1,max_n+1):
        if (write_mult + (read_mult*(i-1))) < i:
            return i
    return None


def prefix_index(blocks):
    # TODO 3: one (key, cumulative_tokens) pair per block.
    #   key i is a sha256 hex string that identifies blocks 0..i, INCLUDING where the boundaries between them are
    #     (["ab", "c"] and ["a", "bc"] must give different keys at index 1).
    #     Two prompts that agree on blocks 0..i get the same key i, whatever comes after.
    #     Hint: chain them. key_i = sha256(key_(i-1) + separator + text_i).
    #   cumulative_tokens i = tokens of blocks 0..i.
    result = []
    previous_key = ""
    cumulative_tokens=0

    for block in blocks:
        cumulative_tokens+= block["tokens"]
        previous_key = hashlib.sha256((previous_key + "|"+ block["text"]).encode()).hexdigest()
        result.append((previous_key,cumulative_tokens))
    return result




class PromptCache:
    """The provider's side of prompt caching: which prefixes are stored, and until when."""

    def __init__(self, min_tokens=MIN_TOKENS, lookback=LOOKBACK):
        self.min_tokens = min_tokens
        self.lookback = lookback
        self.entries = {}   # prefix key -> {"expires": seconds, "ttl": seconds}

    def send(self, blocks, breakpoints, now, ttl="5m"):
        # TODO 4: process one request that STARTS at time `now` (seconds). Return its usage dict.
        #   4a. Forget every entry whose "expires" <= now.
        #   4b. Read. For every breakpoint b, look at positions b, b-1, ..., b-(lookback-1) (not below 0).
        #       The furthest position (over all breakpoints) whose key has an entry is the read point.
        #       cache_read_input_tokens = cumulative tokens through the read point (0 if nothing was found).
        #       A read refreshes that entry: expires = now + its own "ttl".
        #   4c. Write. Every breakpoint past the read point whose cumulative tokens >= self.min_tokens gets an entry,
        #       expires = now + TTL_SECONDS[ttl]. Breakpoints below the minimum are skipped with no error.
        #       cache_creation_input_tokens = cumulative tokens at the furthest breakpoint written, minus the read
        #       tokens (0 if nothing was written).
        #   4d. input_tokens = every remaining token of the prompt.
        self.entries = {key:value for key,value in self.entries.items() if value["expires"] > now}
        prefixes = prefix_index(blocks)
        cache_read_input_tokens = 0
        read_point = -1
        for b in breakpoints:
            for i in range(b, max(-1, b-self.lookback), -1):
                key, token = prefixes[i]
                if key in self.entries:
                    read_point = max(read_point,i)
                    break

        if read_point != -1:
            cache_key, cache_read_input_tokens = prefixes[read_point]
            self.entries[cache_key]["expires"]= now +  self.entries[cache_key]["ttl"]

        cache_creation_input_tokens = 0
        write_point = -1

        for b in breakpoints:
            key, tokens = prefixes[b]

            if b > read_point and tokens >= self.min_tokens:
                self.entries[key] = {
                    "expires": now + TTL_SECONDS[ttl],
                    "ttl": TTL_SECONDS[ttl]
                }
                write_point = max(write_point, b)
        if write_point!= -1:
            key, cumulative_tokens = prefixes[write_point]
            cache_creation_input_tokens = cumulative_tokens - cache_read_input_tokens

        total_tokens = prefixes[-1][1] if prefixes else 0
        return {
                    "input_tokens": total_tokens - (cache_creation_input_tokens+cache_read_input_tokens),
                    "cache_creation_input_tokens": cache_creation_input_tokens,
                    "cache_read_input_tokens": cache_read_input_tokens
                }



def first_divergence(prev_blocks, cur_blocks):
    # TODO 5: where did the cache break? Compare the previous request's blocks with this one's, in order.
    #   - At the first block whose text differs: return (block_index, char_offset), where char_offset is the first
    #     character that differs (if one text is a prefix of the other, it's the shorter text's length).
    #   - If every overlapping block matches but cur has FEWER blocks than prev (history was cut): (len(cur_blocks), 0).
    #   - Otherwise cur repeats all of prev, maybe with more blocks after it (append-only, cache-safe): None.
    for block_index, (x,y) in enumerate(zip(prev_blocks,cur_blocks)):
        curr_text = y["text"]
        prev_text = x["text"]
        
        if curr_text != prev_text:
            for char_offset, (a,b) in enumerate(zip(prev_text,curr_text)):
                if a != b:
                    return ( block_index, char_offset)
                
            return (block_index, min(len(curr_text),len(prev_text)))
    if len(cur_blocks) < len(prev_blocks):
        return ( len(cur_blocks), 0)
    return None




def lint_prefix(blocks, breakpoints, min_tokens=MIN_TOKENS):
    # TODO 6: pre-flight check before you send. Return a sorted list of (block_index, kind).
    #   - Every block at or before the LAST breakpoint that matches a VOLATILE pattern -> (index, pattern name),
    #     once per pattern name that matches.
    #   - If the cumulative tokens through the last breakpoint are below min_tokens -> (last breakpoint, "below_minimum").
    #   - No breakpoints at all -> [].
    if not breakpoints:
        return []
    last_breakpoint = max(breakpoints)
    warnings = []
    cumulative_tokens = 0
    for i in range(0,last_breakpoint+1):
        text,token = blocks[i]["text"], blocks[i]["tokens"]
        cumulative_tokens+= token
        for kind, pattern in VOLATILE.items():
            if pattern.search(text):
                warnings.append((i, kind))
    if cumulative_tokens < min_tokens:
        warnings.append( (last_breakpoint, "below_minimum") )

    return sorted(warnings)

