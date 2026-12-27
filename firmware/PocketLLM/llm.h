/* llm.h: int8 inference for a tiny llama2.c model, from memory (flash or RAM).
   Adapted from runq.c in karpathy/llama2.c, MIT licence, Copyright (c) 2023 Andrej.
   Changes: weights and tokenizer are read from byte arrays instead of files, the
   embedding row is dequantized on the fly, and generation streams through a callback.
   The same file builds on a PC (for testing) and on an ESP32 or ESP32-S3 (Arduino). */
#pragma once
#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef ESP_PLATFORM
#include <esp_heap_caps.h>
#endif

/* Big buffers go to PSRAM when the board has it, otherwise to normal RAM. */
static void *llm_big(size_t n) {
#ifdef ESP_PLATFORM
  void *p = heap_caps_calloc(1, n, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  if (p) return p;
#endif
  return calloc(1, n);
}

typedef struct { int dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len; } LlmConfig;
typedef struct { const int8_t *q; const float *s; } QTensor;
typedef struct { int8_t *q; float *s; } QBuf;
typedef struct { const char *str; int id; } TokIndex;
typedef struct { float prob; int index; } ProbIndex;

typedef struct {
  LlmConfig c;
  int gs;
  const float *rms_att, *rms_ffn, *rms_final;
  QTensor tok, *wq, *wk, *wv, *wo, *w1, *w2, *w3, wcls;
  float *x, *xb, *xb2, *hb, *hb2, *q, *k, *v, *att, *logits, **key_cache, **value_cache;  /* cache: one block per layer */
  QBuf xq, hq;
  char **vocab; float *scores; TokIndex *sorted; unsigned max_tok_len;
  unsigned char byte_pieces[512];
  ProbIndex *probindex;
  unsigned long long rng;
} Llm;

static const void *llm_tensors(QTensor **out, const void *p, int n, int each, int gs) {
  *out = (QTensor *)malloc(n * sizeof(QTensor));
  for (int i = 0; i < n; i++) {
    (*out)[i].q = (const int8_t *)p; p = (const int8_t *)p + each;
    (*out)[i].s = (const float *)p;  p = (const float *)p + each / gs;
  }
  return p;
}

static int llm_cmp_tok(const void *a, const void *b) { return strcmp(((TokIndex *)a)->str, ((TokIndex *)b)->str); }

/* Bytes of attention cache ("story memory") the model needs per token. */
static inline size_t llm_cache_bytes_per_token(const uint8_t *model) {
  LlmConfig c; memcpy(&c, model + 8, sizeof c);
  return (size_t)c.n_layers * (c.dim * c.n_kv_heads / c.n_heads) * 4 * 2;
}

/* model: the bytes of model.bin (llama2.c export version 2). tok: the bytes of tokenizer .bin.
   max_tokens: longest story to keep in memory, 0 = the model's full context. A smaller value
   lets the model run with less RAM; stories just end sooner.
   Returns 0 when everything is in place, 2 when memory ran out. */
static int llm_init(Llm *m, const uint8_t *model, const uint8_t *tok, int max_tokens) {
  memset(m, 0, sizeof(*m));
  uint32_t magic; int version;
  memcpy(&magic, model, 4); memcpy(&version, model + 4, 4);
  if (magic != 0x616b3432 || version != 2) return 1;
  memcpy(&m->c, model + 8, sizeof(LlmConfig));
  uint8_t shared = model[36];
  memcpy(&m->gs, model + 37, 4);
  LlmConfig *p = &m->c;
  if (max_tokens > 0 && max_tokens < p->seq_len) p->seq_len = max_tokens;
  int hs = p->dim / p->n_heads, kv_dim = p->dim * p->n_kv_heads / p->n_heads, L = p->n_layers;
  const float *f = (const float *)(model + 256);
  m->rms_att = f; f += L * p->dim;
  m->rms_ffn = f; f += L * p->dim;
  m->rms_final = f; f += p->dim;
  const void *w = f;
  QTensor *t;
  w = llm_tensors(&t, w, 1, p->vocab_size * p->dim, m->gs); m->tok = t[0]; free(t);
  w = llm_tensors(&m->wq, w, L, p->dim * p->n_heads * hs, m->gs);
  w = llm_tensors(&m->wk, w, L, p->dim * p->n_kv_heads * hs, m->gs);
  w = llm_tensors(&m->wv, w, L, p->dim * p->n_kv_heads * hs, m->gs);
  w = llm_tensors(&m->wo, w, L, p->n_heads * hs * p->dim, m->gs);
  w = llm_tensors(&m->w1, w, L, p->dim * p->hidden_dim, m->gs);
  w = llm_tensors(&m->w2, w, L, p->hidden_dim * p->dim, m->gs);
  w = llm_tensors(&m->w3, w, L, p->dim * p->hidden_dim, m->gs);
  if (shared) m->wcls = m->tok;
  else { llm_tensors(&t, w, 1, p->dim * p->vocab_size, m->gs); m->wcls = t[0]; free(t); }

  m->x = (float *)calloc(p->dim, 4); m->xb = (float *)calloc(p->dim, 4); m->xb2 = (float *)calloc(p->dim, 4);
  m->hb = (float *)calloc(p->hidden_dim, 4); m->hb2 = (float *)calloc(p->hidden_dim, 4);
  m->q = (float *)calloc(p->dim, 4); m->k = (float *)calloc(kv_dim, 4); m->v = (float *)calloc(kv_dim, 4);
  m->xq.q = (int8_t *)calloc(p->dim, 1); m->xq.s = (float *)calloc(p->dim, 4);
  m->hq.q = (int8_t *)calloc(p->hidden_dim, 1); m->hq.s = (float *)calloc(p->hidden_dim, 4);
  m->att = (float *)calloc(p->n_heads * p->seq_len, 4);
  m->logits = (float *)calloc(p->vocab_size, 4);
  m->probindex = (ProbIndex *)malloc(p->vocab_size * sizeof(ProbIndex));
  m->key_cache = (float **)calloc(L, sizeof(float *));
  m->value_cache = (float **)calloc(L, sizeof(float *));
  if (!m->x || !m->hb || !m->att || !m->logits || !m->probindex || !m->key_cache || !m->value_cache) return 2;
  for (int l = 0; l < L; l++) {
    m->key_cache[l] = (float *)llm_big((size_t)p->seq_len * kv_dim * 4);
    m->value_cache[l] = (float *)llm_big((size_t)p->seq_len * kv_dim * 4);
    if (!m->key_cache[l] || !m->value_cache[l]) return 2;
  }

  /* tokenizer: max_token_length, then for each token: float score, int length, bytes */
  for (int i = 0; i < 256; i++) { m->byte_pieces[i * 2] = (unsigned char)i; m->byte_pieces[i * 2 + 1] = 0; }
  memcpy(&m->max_tok_len, tok, 4); tok += 4;
  m->vocab = (char **)malloc(p->vocab_size * sizeof(char *));
  m->scores = (float *)malloc(p->vocab_size * 4);
  m->sorted = (TokIndex *)malloc(p->vocab_size * sizeof(TokIndex));
  if (!m->vocab || !m->scores || !m->sorted) return 2;
  for (int i = 0; i < p->vocab_size; i++) {
    int len;
    memcpy(m->scores + i, tok, 4); memcpy(&len, tok + 4, 4); tok += 8;
    m->vocab[i] = (char *)malloc(len + 1);
    if (!m->vocab[i]) return 2;
    memcpy(m->vocab[i], tok, len); m->vocab[i][len] = 0; tok += len;
    m->sorted[i].str = m->vocab[i]; m->sorted[i].id = i;
  }
  qsort(m->sorted, p->vocab_size, sizeof(TokIndex), llm_cmp_tok);
  return 0;
}

static void llm_rmsnorm(float *o, const float *x, const float *w, int n) {
  float ss = 0; for (int j = 0; j < n; j++) ss += x[j] * x[j];
  ss = 1.0f / sqrtf(ss / n + 1e-5f);
  for (int j = 0; j < n; j++) o[j] = w[j] * (ss * x[j]);
}

static void llm_softmax(float *x, int n) {
  float mx = x[0]; for (int i = 1; i < n; i++) if (x[i] > mx) mx = x[i];
  float sum = 0; for (int i = 0; i < n; i++) { x[i] = expf(x[i] - mx); sum += x[i]; }
  for (int i = 0; i < n; i++) x[i] /= sum;
}

static void llm_quantize(QBuf *qx, const float *x, int n, int gs) {
  for (int g = 0; g < n / gs; g++) {
    float wmax = 0;
    for (int i = 0; i < gs; i++) { float a = fabsf(x[g * gs + i]); if (a > wmax) wmax = a; }
    float scale = wmax / 127.0f;
    qx->s[g] = scale;
    for (int i = 0; i < gs; i++) qx->q[g * gs + i] = (int8_t)roundf(scale ? x[g * gs + i] / scale : 0);
  }
}

/* W (d,n) @ x (n,) -> out (d,). Almost all the time goes here.
   ponytail: one core; splitting the d rows across both ESP32-S3 cores is the next speed-up. */
static void llm_matmul(float *out, const QBuf *x, const QTensor *w, int n, int d, int gs) {
  for (int i = 0; i < d; i++) {
    float val = 0; const int8_t *wr = w->q + i * n; const float *ws = w->s + i * n / gs;
    for (int j = 0; j < n; j += gs) {
      int32_t iv = 0;
      for (int k = 0; k < gs; k++) iv += (int32_t)x->q[j + k] * (int32_t)wr[j + k];
      val += (float)iv * ws[j / gs] * x->s[j / gs];
    }
    out[i] = val;
  }
}

static float *llm_forward(Llm *m, int token, int pos) {
  LlmConfig *p = &m->c;
  int dim = p->dim, gs = m->gs, kv_dim = p->dim * p->n_kv_heads / p->n_heads;
  int kv_mul = p->n_heads / p->n_kv_heads, hd = p->hidden_dim, hs = dim / p->n_heads;
  float *x = m->x;
  for (int i = 0; i < dim; i++) { int k = token * dim + i; x[i] = m->tok.q[k] * m->tok.s[k / gs]; }

  for (int l = 0; l < p->n_layers; l++) {
    llm_rmsnorm(m->xb, x, m->rms_att + l * dim, dim);
    llm_quantize(&m->xq, m->xb, dim, gs);
    llm_matmul(m->q, &m->xq, m->wq + l, dim, dim, gs);
    llm_matmul(m->k, &m->xq, m->wk + l, dim, kv_dim, gs);
    llm_matmul(m->v, &m->xq, m->wv + l, dim, kv_dim, gs);
    for (int i = 0; i < dim; i += 2) {  /* RoPE */
      float fr = 1.0f / powf(10000.0f, (i % hs) / (float)hs), val = pos * fr, c = cosf(val), s = sinf(val);
      for (int v = 0; v < (i < kv_dim ? 2 : 1); v++) {
        float *vec = v == 0 ? m->q : m->k, a = vec[i], b = vec[i + 1];
        vec[i] = a * c - b * s; vec[i + 1] = a * s + b * c;
      }
    }
    float *kc = m->key_cache[l], *vc = m->value_cache[l];
    memcpy(kc + pos * kv_dim, m->k, kv_dim * 4);
    memcpy(vc + pos * kv_dim, m->v, kv_dim * 4);
    for (int h = 0; h < p->n_heads; h++) {
      float *q = m->q + h * hs, *att = m->att + h * p->seq_len, *xb = m->xb + h * hs;
      for (int t = 0; t <= pos; t++) {
        float *k = kc + t * kv_dim + (h / kv_mul) * hs, sc = 0;
        for (int i = 0; i < hs; i++) sc += q[i] * k[i];
        att[t] = sc / sqrtf((float)hs);
      }
      llm_softmax(att, pos + 1);
      memset(xb, 0, hs * 4);
      for (int t = 0; t <= pos; t++) {
        float *v = vc + t * kv_dim + (h / kv_mul) * hs, a = att[t];
        for (int i = 0; i < hs; i++) xb[i] += a * v[i];
      }
    }
    llm_quantize(&m->xq, m->xb, dim, gs);
    llm_matmul(m->xb2, &m->xq, m->wo + l, dim, dim, gs);
    for (int i = 0; i < dim; i++) x[i] += m->xb2[i];

    llm_rmsnorm(m->xb, x, m->rms_ffn + l * dim, dim);
    llm_quantize(&m->xq, m->xb, dim, gs);
    llm_matmul(m->hb, &m->xq, m->w1 + l, dim, hd, gs);
    llm_matmul(m->hb2, &m->xq, m->w3 + l, dim, hd, gs);
    for (int i = 0; i < hd; i++) { float v = m->hb[i]; v *= 1.0f / (1.0f + expf(-v)); m->hb[i] = v * m->hb2[i]; }
    llm_quantize(&m->hq, m->hb, hd, gs);
    llm_matmul(m->xb, &m->hq, m->w2 + l, hd, dim, gs);
    for (int i = 0; i < dim; i++) x[i] += m->xb[i];
  }
  llm_rmsnorm(x, x, m->rms_final, dim);
  llm_quantize(&m->xq, x, dim, gs);
  llm_matmul(m->logits, &m->xq, &m->wcls, dim, p->vocab_size, gs);
  return m->logits;
}

static int llm_lookup(Llm *m, const char *s) {
  TokIndex key = {s, 0};
  TokIndex *r = (TokIndex *)bsearch(&key, m->sorted, m->c.vocab_size, sizeof(TokIndex), llm_cmp_tok);
  return r ? r->id : -1;
}

/* BPE encode, as in run.c: <s>, a dummy space, then merge the best pairs. */
static void llm_encode(Llm *m, const char *text, int *tokens, int *n) {
  char *buf = (char *)malloc(m->max_tok_len * 2 + 3);
  size_t len = 0;
  *n = 0;
  tokens[(*n)++] = 1;
  if (text[0]) tokens[(*n)++] = llm_lookup(m, " ");
  for (const char *c = text; *c; c++) {
    if ((*c & 0xC0) != 0x80) len = 0;
    buf[len++] = *c; buf[len] = 0;
    if ((*(c + 1) & 0xC0) == 0x80 && len < 4) continue;
    int id = llm_lookup(m, buf);
    if (id != -1) tokens[(*n)++] = id;
    else for (size_t i = 0; i < len; i++) tokens[(*n)++] = (unsigned char)buf[i] + 3;
    len = 0;
  }
  for (;;) {
    float best = -1e10f; int best_id = -1, best_i = -1;
    for (int i = 0; i < *n - 1; i++) {
      snprintf(buf, m->max_tok_len * 2 + 3, "%s%s", m->vocab[tokens[i]], m->vocab[tokens[i + 1]]);
      int id = llm_lookup(m, buf);
      if (id != -1 && m->scores[id] > best) { best = m->scores[id]; best_id = id; best_i = i; }
    }
    if (best_i == -1) break;
    tokens[best_i] = best_id;
    for (int i = best_i + 1; i < *n - 1; i++) tokens[i] = tokens[i + 1];
    (*n)--;
  }
  free(buf);
}

static const char *llm_decode(Llm *m, int prev, int token) {
  const char *piece = m->vocab[token];
  if (prev == 1 && piece[0] == ' ') piece++;
  unsigned char b;
  if (sscanf(piece, "<0x%02hhX>", &b) == 1) piece = (const char *)m->byte_pieces + b * 2;
  return piece;
}

static float llm_rand(unsigned long long *s) {
  *s ^= *s >> 12; *s ^= *s << 25; *s ^= *s >> 27;
  return (unsigned)((*s * 0x2545F4914F6CDD1Dull) >> 32 >> 8) / 16777216.0f;
}

static int llm_cmp_prob(const void *a, const void *b) {
  float x = ((ProbIndex *)a)->prob, y = ((ProbIndex *)b)->prob;
  return x > y ? -1 : x < y ? 1 : 0;
}

/* temperature 0 = always the most likely token; otherwise top-p sampling, as in run.c */
static int llm_sample(Llm *m, float *logits, float temp, float topp) {
  int n = m->c.vocab_size;
  if (temp == 0) { int b = 0; for (int i = 1; i < n; i++) if (logits[i] > logits[b]) b = i; return b; }
  for (int i = 0; i < n; i++) logits[i] /= temp;
  llm_softmax(logits, n);
  float coin = llm_rand(&m->rng), cut = (1.0f - topp) / (n - 1);
  int n0 = 0;
  for (int i = 0; i < n; i++) if (logits[i] >= cut) { m->probindex[n0].index = i; m->probindex[n0++].prob = logits[i]; }
  qsort(m->probindex, n0, sizeof(ProbIndex), llm_cmp_prob);
  float cum = 0; int last = n0 - 1;
  for (int i = 0; i < n0; i++) { cum += m->probindex[i].prob; if (cum > topp) { last = i; break; } }
  float r = coin * cum, cdf = 0;
  for (int i = 0; i <= last; i++) { cdf += m->probindex[i].prob; if (r < cdf) return m->probindex[i].index; }
  return m->probindex[last].index;
}

/* Writes the prompt and the story through emit(), piece by piece. Stops at the next <s>
   (end of story) or after `steps` tokens. Returns how many tokens were generated. */
static int llm_generate(Llm *m, const char *prompt, int steps, float temp, float topp,
                        void (*emit)(const char *piece, void *ctx), void *ctx) {
  int *toks = (int *)malloc((strlen(prompt) + 3) * sizeof(int)), n = 0;
  llm_encode(m, prompt, toks, &n);
  if (steps > m->c.seq_len) steps = m->c.seq_len;
  int token = toks[0], next, pos = 0, made = 0;
  while (pos < steps) {
    float *logits = llm_forward(m, token, pos);
    if (pos < n - 1) next = toks[pos + 1];
    else { next = llm_sample(m, logits, temp, topp); made++; }
    pos++;
    if (next == 1) break;
    const char *piece = llm_decode(m, token, next);
    if (piece[0] && (piece[1] || isprint((unsigned char)piece[0]) || isspace((unsigned char)piece[0]))) emit(piece, ctx);
    token = next;
  }
  free(toks);
  return made;
}
