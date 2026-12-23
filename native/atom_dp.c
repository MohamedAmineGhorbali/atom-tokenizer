/*
 * Native C11 flat-array Prefix-Trie and Backward DP segmentation kernel
 * for ATOM Tokenizer.
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define ATOM_API __declspec(dllexport)
#else
#define ATOM_API
#endif

#define TIE_EPS 1e-12
#define STACK_MAX_N 2048

typedef struct {
    int32_t next[256];
    int32_t token_id;
    double cost;
} TrieNode;

typedef struct {
    TrieNode* nodes;
    size_t count;
    size_t capacity;
    size_t max_len;
} AtomTrie;

static void init_node(TrieNode* node) {
    for (int i = 0; i < 256; ++i) {
        node->next[i] = -1;
    }
    node->token_id = -1;
    node->cost = 0.0;
}

ATOM_API AtomTrie* atom_trie_create(size_t initial_cap) {
    if (initial_cap < 64) {
        initial_cap = 64;
    }
    AtomTrie* trie = (AtomTrie*)malloc(sizeof(AtomTrie));
    if (!trie) return NULL;
    trie->nodes = (TrieNode*)malloc(initial_cap * sizeof(TrieNode));
    if (!trie->nodes) {
        free(trie);
        return NULL;
    }
    trie->count = 1;
    trie->capacity = initial_cap;
    trie->max_len = 0;
    init_node(&trie->nodes[0]);
    return trie;
}

ATOM_API void atom_trie_free(AtomTrie* trie) {
    if (!trie) return;
    free(trie->nodes);
    free(trie);
}

ATOM_API int atom_trie_insert(
    AtomTrie* trie,
    const uint8_t* piece,
    size_t len,
    int32_t token_id,
    double cost
) {
    if (!trie || !piece || len == 0) return -1;
    int32_t node = 0;
    for (size_t i = 0; i < len; ++i) {
        uint8_t b = piece[i];
        int32_t nxt = trie->nodes[node].next[b];
        if (nxt < 0) {
            if (trie->count >= trie->capacity) {
                size_t new_cap = trie->capacity * 2;
                TrieNode* new_nodes = (TrieNode*)realloc(trie->nodes, new_cap * sizeof(TrieNode));
                if (!new_nodes) return -1;
                trie->nodes = new_nodes;
                trie->capacity = new_cap;
            }
            nxt = (int32_t)trie->count++;
            init_node(&trie->nodes[nxt]);
            trie->nodes[node].next[b] = nxt;
        }
        node = nxt;
    }
    trie->nodes[node].token_id = token_id;
    trie->nodes[node].cost = cost;
    if (len > trie->max_len) {
        trie->max_len = len;
    }
    return 0;
}

static size_t segment_internal(
    const AtomTrie* trie,
    const uint8_t* data,
    size_t n,
    int longest_first,
    int32_t* out_ids,
    double* dp,
    size_t* next_end,
    int32_t* next_tid
) {
    dp[n] = 0.0;
    const TrieNode* nodes = trie->nodes;
    const size_t max_len = trie->max_len;

    for (size_t idx = n; idx > 0; --idx) {
        size_t i = idx - 1;
        int32_t node = 0;
        size_t limit = i + max_len;
        if (limit > n) limit = n;

        double best_cost = INFINITY;
        size_t best_end = i + 1;
        int32_t best_tid = -1;

        for (size_t pos = i; pos < limit; ++pos) {
            int32_t nxt = nodes[node].next[data[pos]];
            if (nxt < 0) break;
            node = nxt;
            int32_t tid = nodes[node].token_id;
            if (tid >= 0) {
                size_t j = pos + 1;
                double cand = nodes[node].cost + dp[j];
                if (cand < best_cost - TIE_EPS) {
                    best_cost = cand;
                    best_end = j;
                    best_tid = tid;
                } else if (fabs(cand - best_cost) <= TIE_EPS) {
                    if ((longest_first && j > best_end) || (!longest_first && j < best_end)) {
                        best_cost = cand;
                        best_end = j;
                        best_tid = tid;
                    }
                }
            }
        }
        dp[i] = best_cost;
        next_end[i] = best_end;
        next_tid[i] = best_tid;
    }

    size_t out_len = 0;
    size_t i = 0;
    while (i < n) {
        out_ids[out_len++] = next_tid[i];
        i = next_end[i];
    }
    return out_len;
}

ATOM_API int32_t atom_trie_segment(
    const AtomTrie* trie,
    const uint8_t* data,
    size_t n,
    int longest_first,
    int32_t* out_ids
) {
    if (!trie || !data || !out_ids || n == 0) return 0;

    if (n <= STACK_MAX_N) {
        double dp[STACK_MAX_N + 1];
        size_t next_end[STACK_MAX_N];
        int32_t next_tid[STACK_MAX_N];
        return (int32_t)segment_internal(trie, data, n, longest_first, out_ids, dp, next_end, next_tid);
    }

    double* dp = (double*)malloc((n + 1) * sizeof(double));
    size_t* next_end = (size_t*)malloc(n * sizeof(size_t));
    int32_t* next_tid = (int32_t*)malloc(n * sizeof(int32_t));
    if (!dp || !next_end || !next_tid) {
        free(dp);
        free(next_end);
        free(next_tid);
        return -1;
    }
    size_t out_len = segment_internal(trie, data, n, longest_first, out_ids, dp, next_end, next_tid);
    free(dp);
    free(next_end);
    free(next_tid);
    return (int32_t)out_len;
}

ATOM_API int atom_trie_viterbi_counts(
    const AtomTrie* trie,
    const uint8_t* concat_chunks,
    const int32_t* chunk_lens,
    const int32_t* chunk_weights,
    size_t num_chunks,
    double* out_counts,
    size_t num_tokens
) {
    if (!trie || !out_counts) return -1;
    memset(out_counts, 0, num_tokens * sizeof(double));
    if (num_chunks == 0) return 0;

    double stack_dp[STACK_MAX_N + 1];
    size_t stack_end[STACK_MAX_N];
    int32_t stack_tid[STACK_MAX_N];
    int32_t stack_out[STACK_MAX_N];

    size_t offset = 0;
    for (size_t c = 0; c < num_chunks; ++c) {
        size_t n = (size_t)chunk_lens[c];
        double w = (double)chunk_weights[c];
        if (n == 0) continue;

        if (n <= STACK_MAX_N) {
            size_t out_len = segment_internal(
                trie, concat_chunks + offset, n, 1, stack_out, stack_dp, stack_end, stack_tid
            );
            for (size_t k = 0; k < out_len; ++k) {
                out_counts[stack_out[k]] += w;
            }
        } else {
            double* dp = (double*)malloc((n + 1) * sizeof(double));
            size_t* next_end = (size_t*)malloc(n * sizeof(size_t));
            int32_t* next_tid = (int32_t*)malloc(n * sizeof(int32_t));
            int32_t* out_ids = (int32_t*)malloc(n * sizeof(int32_t));
            if (!dp || !next_end || !next_tid || !out_ids) {
                free(dp); free(next_end); free(next_tid); free(out_ids);
                return -1;
            }
            size_t out_len = segment_internal(
                trie, concat_chunks + offset, n, 1, out_ids, dp, next_end, next_tid
            );
            for (size_t k = 0; k < out_len; ++k) {
                out_counts[out_ids[k]] += w;
            }
            free(dp); free(next_end); free(next_tid); free(out_ids);
        }
        offset += n;
    }
    return 0;
}
