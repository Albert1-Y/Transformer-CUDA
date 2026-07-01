#include "../../include/attention/MultiHeadAttention.h"

void permute_heads(const Tensor& src, Tensor& dst) {
    int batch = src.shape[0], seq = src.shape[1], heads = src.shape[2], dk = src.shape[3];
    auto data = src.toVector();
    std::vector<float> h_out(batch * heads * seq * dk, 0.0f);
    for (int b = 0; b < batch; b++) {
        for (int s = 0; s < seq; s++) {
            for (int h = 0; h < heads; h++) {
                for (int d = 0; d < dk; d++) {
                    int src_idx = ((b * seq + s) * heads + h) * dk + d;
                    int dst_idx = ((b * heads + h) * seq + s) * dk + d;
                    h_out[dst_idx] = data[src_idx];
                }
            }
        }
    }
    dst = Tensor({batch, heads, seq, dk});
    dst.copyFromHost(h_out.data());
}

void unpermute_heads(const Tensor& src, Tensor& dst) {
    int batch = src.shape[0], heads = src.shape[1], seq = src.shape[2], dk = src.shape[3];
    auto data = src.toVector();
    std::vector<float> h_out(batch * seq * heads * dk, 0.0f);
    for (int b = 0; b < batch; b++) {
        for (int h = 0; h < heads; h++) {
            for (int s = 0; s < seq; s++) {
                for (int d = 0; d < dk; d++) {
                    int src_idx = ((b * heads + h) * seq + s) * dk + d;
                    int dst_idx = ((b * seq + s) * heads + h) * dk + d;
                    h_out[dst_idx] = data[src_idx];
                }
            }
        }
    }
    dst = Tensor({batch, seq, heads, dk});
    dst.copyFromHost(h_out.data());
}

void concat_heads(const Tensor& src, Tensor& dst, int d_model) {
    int batch = src.shape[0], heads = src.shape[1], seq = src.shape[2], dk = src.shape[3];
    auto data = src.toVector();
    std::vector<float> h_out(batch * seq * d_model, 0.0f);
    for (int b = 0; b < batch; b++) {
        for (int h = 0; h < heads; h++) {
            for (int s = 0; s < seq; s++) {
                for (int d = 0; d < dk; d++) {
                    int src_idx = ((b * heads + h) * seq + s) * dk + d;
                    int dst_idx = (b * seq + s) * d_model + h * dk + d;
                    h_out[dst_idx] = data[src_idx];
                }
            }
        }
    }
    dst = Tensor({batch, seq, d_model});
    dst.copyFromHost(h_out.data());
}

void split_heads_backward(const Tensor& grad, Tensor& d_attn_out, int num_heads, int d_k) {
    int batch = grad.shape[0], seq = grad.shape[1], d_model = grad.shape[2];
    auto data = grad.toVector();
    std::vector<float> h_out(batch * num_heads * seq * d_k, 0.0f);
    for (int b = 0; b < batch; b++) {
        for (int h = 0; h < num_heads; h++) {
            for (int s = 0; s < seq; s++) {
                for (int d = 0; d < d_k; d++) {
                    int src_idx = (b * seq + s) * d_model + h * d_k + d;
                    int dst_idx = ((b * num_heads + h) * seq + s) * d_k + d;
                    h_out[dst_idx] = data[src_idx];
                }
            }
        }
    }
    d_attn_out = Tensor({batch, num_heads, seq, d_k});
    d_attn_out.copyFromHost(h_out.data());
}

MultiHeadAttention::MultiHeadAttention(int d_model, int num_heads)
    : d_model(d_model), num_heads(num_heads), d_k(d_model / num_heads),
      W_q(d_model, d_model), W_k(d_model, d_model),
      W_v(d_model, d_model), W_o(d_model, d_model) {}

Tensor MultiHeadAttention::forward(const Tensor& Q, const Tensor& K, const Tensor& V) {
    int batch_size = Q.shape[0];
    int seq_len = Q.shape[1];

    Q_proj_cache = W_q.forward(Q);
    K_proj_cache = W_k.forward(K);
    V_proj_cache = W_v.forward(V);

    Q_proj_cache.reshape({batch_size, seq_len, num_heads, d_k});
    K_proj_cache.reshape({batch_size, seq_len, num_heads, d_k});
    V_proj_cache.reshape({batch_size, seq_len, num_heads, d_k});

    Tensor Q_perm, K_perm, V_perm;
    permute_heads(Q_proj_cache, Q_perm);
    permute_heads(K_proj_cache, K_perm);
    permute_heads(V_proj_cache, V_perm);

    attn_out_cache = attention.forward(Q_perm, K_perm, V_perm);

    Tensor concat;
    concat_heads(attn_out_cache, concat, d_model);
    concat_cache = concat;

    Tensor out = W_o.forward(concat);
    out.reshape({batch_size, seq_len, d_model});
    return out;
}

Tensor MultiHeadAttention::backward(const Tensor& input_Q, const Tensor& input_K,
                                      const Tensor& input_V, const Tensor& grad_output,
                                      float lr) {
    int batch_size = input_Q.shape[0];
    int seq_len = input_Q.shape[1];
    int num_heads = this->num_heads;
    int d_k = this->d_k;

    Tensor d_concat = W_o.backward(concat_cache, grad_output, lr);

    Tensor d_attn_perm;
    split_heads_backward(d_concat, d_attn_perm, num_heads, d_k);

    Tensor dQ_perm, dK_perm, dV_perm;
    attention.backward(d_attn_perm, dQ_perm, dK_perm, dV_perm);

    Tensor dQ_reshape, dK_reshape, dV_reshape;
    unpermute_heads(dQ_perm, dQ_reshape);
    unpermute_heads(dK_perm, dK_reshape);
    unpermute_heads(dV_perm, dV_reshape);

    dQ_reshape.reshape({batch_size, seq_len, d_model});
    dK_reshape.reshape({batch_size, seq_len, d_model});
    dV_reshape.reshape({batch_size, seq_len, d_model});

    Tensor dQ = W_q.backward(input_Q, dQ_reshape, lr);
    Tensor dK = W_k.backward(input_K, dK_reshape, lr);
    Tensor dV = W_v.backward(input_V, dV_reshape, lr);

    return dQ;
}
