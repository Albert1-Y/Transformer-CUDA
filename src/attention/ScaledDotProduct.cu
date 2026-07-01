#include "../../include/attention/ScaledDotProduct.h"
#include <cmath>

Tensor ScaledDotProductAttention::forward(const Tensor& Q, const Tensor& K, const Tensor& V) {
    Q_cache = Q;
    K_cache = K;
    V_cache = V;

    int batch_size = Q.shape[0];
    int num_heads = Q.shape[1];
    int seq_len = Q.shape[2];
    int d_k = Q.shape[3];

    scale = 1.0f / sqrtf((float)d_k);

    std::vector<float> h_Q = Q.toVector();
    std::vector<float> h_K = K.toVector();
    std::vector<float> h_V = V.toVector();

    std::vector<float> h_scores(batch_size * num_heads * seq_len * seq_len, 0.0f);

    for (int b = 0; b < batch_size; b++) {
        for (int h = 0; h < num_heads; h++) {
            for (int i = 0; i < seq_len; i++) {
                for (int j = 0; j < seq_len; j++) {
                    float sum = 0.0f;
                    for (int k = 0; k < d_k; k++) {
                        int q_idx = ((b * num_heads + h) * seq_len + i) * d_k + k;
                        int k_idx = ((b * num_heads + h) * seq_len + j) * d_k + k;
                        sum += h_Q[q_idx] * h_K[k_idx];
                    }
                    h_scores[((b * num_heads + h) * seq_len + i) * seq_len + j] = sum * scale;
                }
            }
        }
    }

    for (int b = 0; b < batch_size; b++) {
        for (int h = 0; h < num_heads; h++) {
            for (int i = 0; i < seq_len; i++) {
                int base = ((b * num_heads + h) * seq_len + i) * seq_len;
                float max_val = h_scores[base];
                for (int j = 1; j < seq_len; j++) {
                    if (h_scores[base + j] > max_val) max_val = h_scores[base + j];
                }
                float sum = 0.0f;
                for (int j = 0; j < seq_len; j++) {
                    h_scores[base + j] = expf(h_scores[base + j] - max_val);
                    sum += h_scores[base + j];
                }
                for (int j = 0; j < seq_len; j++) {
                    h_scores[base + j] /= sum;
                }
            }
        }
    }

    Tensor scores({batch_size, num_heads, seq_len, seq_len});
    scores.copyFromHost(h_scores.data());
    attention_weights = scores;

    std::vector<float> h_output(batch_size * num_heads * seq_len * d_k, 0.0f);
    for (int b = 0; b < batch_size; b++) {
        for (int h = 0; h < num_heads; h++) {
            for (int i = 0; i < seq_len; i++) {
                for (int k = 0; k < d_k; k++) {
                    float sum = 0.0f;
                    for (int j = 0; j < seq_len; j++) {
                        int attn_idx = ((b * num_heads + h) * seq_len + i) * seq_len + j;
                        int v_idx = ((b * num_heads + h) * seq_len + j) * d_k + k;
                        sum += h_scores[attn_idx] * h_V[v_idx];
                    }
                    h_output[((b * num_heads + h) * seq_len + i) * d_k + k] = sum;
                }
            }
        }
    }

    Tensor output({batch_size, num_heads, seq_len, d_k});
    output.copyFromHost(h_output.data());
    output_cache = output;
    return output;
}

void ScaledDotProductAttention::backward(const Tensor& grad_output,
                                          Tensor& dQ, Tensor& dK, Tensor& dV) {
    int batch_size = Q_cache.shape[0];
    int num_heads = Q_cache.shape[1];
    int seq_len = Q_cache.shape[2];
    int d_k = Q_cache.shape[3];

    std::vector<float> h_Q = Q_cache.toVector();
    std::vector<float> h_K = K_cache.toVector();
    std::vector<float> h_V = V_cache.toVector();
    std::vector<float> h_P = attention_weights.toVector();
    std::vector<float> h_dO = grad_output.toVector();

    std::vector<float> h_dV(batch_size * num_heads * seq_len * d_k, 0.0f);
    std::vector<float> h_dS(batch_size * num_heads * seq_len * seq_len, 0.0f);
    std::vector<float> h_dP(batch_size * num_heads * seq_len * seq_len, 0.0f);

    for (int b = 0; b < batch_size; b++) {
        for (int h = 0; h < num_heads; h++) {
            int nh = b * num_heads + h;
            for (int i = 0; i < seq_len; i++) {
                for (int k = 0; k < d_k; k++) {
                    float grad_val = h_dO[(nh * seq_len + i) * d_k + k];
                    for (int j = 0; j < seq_len; j++) {
                        int v_idx = (nh * seq_len + j) * d_k + k;
                        h_dV[v_idx] += h_P[(nh * seq_len + i) * seq_len + j] * grad_val;
                        h_dP[(nh * seq_len + i) * seq_len + j] += grad_val * h_V[v_idx];
                    }
                }
            }
        }
    }

    for (int b = 0; b < batch_size; b++) {
        for (int h = 0; h < num_heads; h++) {
            int nh = b * num_heads + h;
            for (int i = 0; i < seq_len; i++) {
                float dot = 0.0f;
                for (int j = 0; j < seq_len; j++) {
                    dot += h_dP[(nh * seq_len + i) * seq_len + j] *
                           h_P[(nh * seq_len + i) * seq_len + j];
                }
                for (int j = 0; j < seq_len; j++) {
                    int idx = (nh * seq_len + i) * seq_len + j;
                    h_dS[idx] = h_P[idx] * (h_dP[idx] - dot) * scale;
                }
            }
        }
    }

    std::vector<float> h_dQ(batch_size * num_heads * seq_len * d_k, 0.0f);
    std::vector<float> h_dK(batch_size * num_heads * seq_len * d_k, 0.0f);

    for (int b = 0; b < batch_size; b++) {
        for (int h = 0; h < num_heads; h++) {
            int nh = b * num_heads + h;
            for (int i = 0; i < seq_len; i++) {
                for (int k = 0; k < d_k; k++) {
                    float sum_q = 0.0f, sum_k = 0.0f;
                    for (int j = 0; j < seq_len; j++) {
                        sum_q += h_dS[(nh * seq_len + i) * seq_len + j] * h_K[(nh * seq_len + j) * d_k + k];
                        sum_k += h_dS[(nh * seq_len + j) * seq_len + i] * h_Q[(nh * seq_len + j) * d_k + k];
                    }
                    h_dQ[(nh * seq_len + i) * d_k + k] = sum_q;
                    h_dK[(nh * seq_len + i) * d_k + k] = sum_k;
                }
            }
        }
    }

    dQ = Tensor({batch_size, num_heads, seq_len, d_k});
    dK = Tensor({batch_size, num_heads, seq_len, d_k});
    dV = Tensor({batch_size, num_heads, seq_len, d_k});

    dQ.copyFromHost(h_dQ.data());
    dK.copyFromHost(h_dK.data());
    dV.copyFromHost(h_dV.data());
}
