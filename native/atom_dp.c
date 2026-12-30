/*
 * Native C11 Compact Prefix-Trie and Backward DP segmentation kernel
 * for ATOM Tokenizer.
 *
 * Uses O(1) 256-way lookup at the root (node 0) and compact sorted edge
 * arrays for all deeper nodes (~40x smaller memory footprint than dense
 * 256-way nodes, enabling 32k-128k+ vocabularies in L2/L3 cache).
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

#define REL_TIE_EPS 1e-9
#define STACK_MAX_N 2048

typedef struct {
    uint8_t byte;
    int32_t child;
} TrieEdge;

typedef struct {
    TrieEdge* edges;
    uint16_t num_edges;
    uint16_t cap_edges;
    int32_t token_id;
    double cost;
} CompactNode;

typedef struct {
    int32_t root_next[256];
    CompactNode* nodes;
    size_t count;
    size_t capacity;
    size_t max_len;
} AtomTrie;

static void init_node(CompactNode* node) {
    node->edges = NULL;
    node->num_edges = 0;
    node->cap_edges = 0;
    node->token_id = -1;
    node->cost = 0.0;
}

static inline int32_t find_child(const AtomTrie* trie, int32_t node_idx, uint8_t b) {
    if (node_idx == 0) {
        return trie->root_next[b];
    }
    const CompactNode* node = &trie->nodes[node_idx];
    uint16_t n = node->num_edges;
    const TrieEdge* edges = node->edges;

    if (n <= 8) {
        for (uint16_t i = 0; i < n; ++i) {
            if (edges[i].byte == b) return edges[i].child;
            if (edges[i].byte > b) return -1;
        }
        return -1;
    }

    uint16_t lo = 0, hi = n;
    while (lo < hi) {
        uint16_t mid = lo + (hi - lo) / 2;
        uint8_t mb = edges[mid].byte;
        if (mb == b) return edges[mid].child;
        if (mb < b) lo = mid + 1;
        else hi = mid;
    }
    return -1;
}

static int add_edge(CompactNode* node, uint8_t b, int32_t child) {
    uint16_t n = node->num_edges;
    if (n >= node->cap_edges) {
        uint16_t new_cap = node->cap_edges == 0 ? 4 : (uint16_t)(node->cap_edges * 2);
        if (new_cap < n + 1) new_cap = (uint16_t)(n + 1);
        TrieEdge* new_edges = (TrieEdge*)realloc(node->edges, new_cap * sizeof(TrieEdge));
        if (!new_edges) return -1;
        node->edges = new_edges;
        node->cap_edges = new_cap;
    }
    uint16_t pos = n;
    while (pos > 0 && node->edges[pos - 1].byte > b) {
        node->edges[pos] = node->edges[pos - 1];
        --pos;
    }
    node->edges[pos].byte = b;
    node->edges[pos].child = child;
    node->num_edges = (uint16_t)(n + 1);
    return 0;
}

ATOM_API AtomTrie* atom_trie_create(size_t initial_cap) {
    if (initial_cap < 64) {
        initial_cap = 64;
    }
    AtomTrie* trie = (AtomTrie*)malloc(sizeof(AtomTrie));
    if (!trie) return NULL;
    trie->nodes = (CompactNode*)malloc(initial_cap * sizeof(CompactNode));
    if (!trie->nodes) {
        free(trie);
        return NULL;
    }
    for (int i = 0; i < 256; ++i) {
        trie->root_next[i] = -1;
    }
    trie->count = 1;
    trie->capacity = initial_cap;
    trie->max_len = 0;
    init_node(&trie->nodes[0]);
    return trie;
}

ATOM_API void atom_trie_free(AtomTrie* trie) {
    if (!trie) return;
    for (size_t i = 0; i < trie->count; ++i) {
        free(trie->nodes[i].edges);
    }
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
        int32_t nxt = find_child(trie, node, b);
        if (nxt < 0) {
            if (trie->count >= trie->capacity) {
                size_t new_cap = trie->capacity * 2;
                CompactNode* new_nodes = (CompactNode*)realloc(trie->nodes, new_cap * sizeof(CompactNode));
                if (!new_nodes) return -1;
                trie->nodes = new_nodes;
                trie->capacity = new_cap;
            }
            nxt = (int32_t)trie->count++;
            init_node(&trie->nodes[nxt]);
            if (node == 0) {
                trie->root_next[b] = nxt;
            } else {
                if (add_edge(&trie->nodes[node], b, nxt) != 0) return -1;
            }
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
    const CompactNode* nodes = trie->nodes;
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
            int32_t nxt = find_child(trie, node, data[pos]);
            if (nxt < 0) break;
            node = nxt;
            int32_t tid = nodes[node].token_id;
            if (tid >= 0) {
                size_t j = pos + 1;
                double cand = nodes[node].cost + dp[j];
                if (isinf(best_cost)) {
                    best_cost = cand;
                    best_end = j;
                    best_tid = tid;
                } else {
                    double scale = fabs(best_cost);
                    if (scale < 1.0) scale = 1.0;
                    double tol = REL_TIE_EPS * scale;
                    if (cand < best_cost - tol) {
                        best_cost = cand;
                        best_end = j;
                        best_tid = tid;
                    } else if (fabs(cand - best_cost) <= tol) {
                        if ((longest_first && j > best_end) || (!longest_first && j < best_end)) {
                            best_cost = cand;
                            best_end = j;
                            best_tid = tid;
                        }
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
    if (!trie || !out_ids) return -1;
    if (n == 0) return 0;
    if (!data) return -1;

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

ATOM_API int64_t atom_trie_segment_batch(
    const AtomTrie* trie,
    const uint8_t* concat_chunks,
    const int32_t* chunk_lens,
    size_t num_chunks,
    int longest_first,
    int32_t* out_ids
) {
    if (!trie || !out_ids) return -1;
    if (num_chunks == 0) return 0;
    if (!concat_chunks || !chunk_lens) return -1;

    double stack_dp[STACK_MAX_N + 1];
    size_t stack_end[STACK_MAX_N];
    int32_t stack_tid[STACK_MAX_N];

    size_t in_offset = 0;
    size_t out_offset = 0;
    for (size_t c = 0; c < num_chunks; ++c) {
        int32_t raw_len = chunk_lens[c];
        if (raw_len < 0) return -1;
        size_t n = (size_t)raw_len;
        if (n == 0) continue;

        if (n <= STACK_MAX_N) {
            out_offset += segment_internal(
                trie,
                concat_chunks + in_offset,
                n,
                longest_first,
                out_ids + out_offset,
                stack_dp,
                stack_end,
                stack_tid
            );
        } else {
            double* dp = (double*)malloc((n + 1) * sizeof(double));
            size_t* next_end = (size_t*)malloc(n * sizeof(size_t));
            int32_t* next_tid = (int32_t*)malloc(n * sizeof(int32_t));
            if (!dp || !next_end || !next_tid) {
                free(dp); free(next_end); free(next_tid);
                return -1;
            }
            out_offset += segment_internal(
                trie,
                concat_chunks + in_offset,
                n,
                longest_first,
                out_ids + out_offset,
                dp,
                next_end,
                next_tid
            );
            free(dp); free(next_end); free(next_tid);
        }
        in_offset += n;
    }
    return (int64_t)out_offset;
}

ATOM_API int atom_trie_viterbi_counts(
    const AtomTrie* trie,
    const uint8_t* concat_chunks,
    const int32_t* chunk_lens,
    const int64_t* chunk_weights,
    size_t num_chunks,
    double* out_counts,
    size_t num_tokens
) {
    if (!trie || !out_counts) return -1;
    if (num_tokens > 0) {
        memset(out_counts, 0, num_tokens * sizeof(double));
    }
    if (num_chunks == 0) return 0;
    if (num_tokens == 0 || !concat_chunks || !chunk_lens || !chunk_weights) return -1;

    double stack_dp[STACK_MAX_N + 1];
    size_t stack_end[STACK_MAX_N];
    int32_t stack_tid[STACK_MAX_N];
    int32_t stack_out[STACK_MAX_N];

    size_t offset = 0;
    for (size_t c = 0; c < num_chunks; ++c) {
        int32_t raw_len = chunk_lens[c];
        if (raw_len < 0) return -1;
        size_t n = (size_t)raw_len;
        double w = (double)chunk_weights[c];
        if (n == 0) continue;

        if (n <= STACK_MAX_N) {
            size_t out_len = segment_internal(
                trie, concat_chunks + offset, n, 1, stack_out, stack_dp, stack_end, stack_tid
            );
            for (size_t k = 0; k < out_len; ++k) {
                int32_t tid = stack_out[k];
                if (tid >= 0 && (size_t)tid < num_tokens) {
                    out_counts[tid] += w;
                }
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
                int32_t tid = out_ids[k];
                if (tid >= 0 && (size_t)tid < num_tokens) {
                    out_counts[tid] += w;
                }
            }
            free(dp); free(next_end); free(next_tid); free(out_ids);
        }
        offset += n;
    }
    return 0;
}
