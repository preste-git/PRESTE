
import torch
import torch.nn.functional as F

import os, math

from specs import finalize_mx_specs
from matmul import matmul as mx_matmul
#from linear import Linear as mx_linear
from mx_ops import quantize_mx_op
from specs import get_backwards_mx_specs
from elemwise_ops import quantize_elemwise_op

from peft.utils.other import transpose


def sym_quant(fp, scale, q_bits):
    fp = fp.to(torch.float32)
    scale = scale.to(torch.float32) # in case of overflow / underflow

    if(type(scale) == torch.Tensor):
        # assert torch.sum(scale == 0.0).item() == 0.0, "Zero is given as a scale factor"
        scale = torch.clamp(scale.abs(), min = 1e-9)
    else:
        assert scale != 0.0, "Zero is given as a scale factor"

    q_max = (2 ** (q_bits - 1) - 1)
    q_int = torch.round(fp / scale).clamp(min = -(q_max + 1), max = q_max)
    q_int = q_int

    return q_int

def sym_dequant(q_int, scale, dtype):

    fp = q_int * scale
    fp = fp.to(dtype)

    return fp


class LoRA_Quant(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, W, bias, A, B, scaling, mx_specs_weight, mx_specs_act, fan_in_fan_out):
        '''
        For this work, each layer of weights and each layer of activations has a distinct step size, represented
        as an fp32 value, initialized to 2h|v|i/√OP , computed on either the initial weights values or the first
        batch of activations, respectively
        '''
        ctx.save_for_backward(x, W, A, B)
        ctx.mx_specs_act = get_backwards_mx_specs(mx_specs_act)
        ctx.mx_specs_weight = get_backwards_mx_specs(mx_specs_weight)
        ctx.other = scaling, fan_in_fan_out

        mx_specs_weight = mx_specs_weight

        W = quantize_mx_op(
                    W,
                    mx_specs=mx_specs_weight,
                    elem_format=mx_specs_weight['w_elem_format'],
                    axes=[-1],
                    round=mx_specs_weight["round_output"]
                )

        # ctx.other = l_scale, gs, g, Qn, Qp
        #w_q = Quantizer(W.transpose(0, 1) + A.transpose(0, 1) @ B.transpose(0, 1) * l_scale)  # (i, o)
        #mm = Qlinear(x, w_q, bias)

        output_tensor = mx_matmul(A.transpose(0,1), B.transpose(0,1), mx_specs=mx_specs_weight)

        output_tensor = transpose(output_tensor, fan_in_fan_out) * scaling
        ## AB quantized before elementwise mult with scaling
        output_tensor = quantize_mx_op(
                                output_tensor,
                                mx_specs=mx_specs_weight,
                                elem_format=mx_specs_weight['w_elem_format'],
                                axes=[-1],
                                round=mx_specs_weight["round_output"]
                            )

        ## result quantized before elementwise accumulation with Weight
        ## weight is already quantized
        # output_tensor = quantize_mx_op(
                                # output_tensor,
                                # mx_specs=mx_specs_weight,
                                # elem_format=mx_specs_weight['w_elem_format'],
                                # axes=[-1],
                                # round=mx_specs_weight["round_output"]
                            # )
        output_tensor = output_tensor + W.transpose(0,1)

        ##### TENDER
        #breakpoint()
#        dtype = output_tensor.dtype
#        q_bits = 4
#        output_tensor_origins = output_tensor
#
#        q_max = (2**(q_bits-1))-1
#
#        scale = (torch.max(torch.abs(output_tensor_origins.clone()), dim=-1, keepdim = True)[0]) / q_max
#        output_tensor = sym_dequant(sym_quant(output_tensor_origins.clone(), scale, q_bits), scale, dtype)
#        #output_tensor = output_tensor.transpose(-1,-2)
#
#        del output_tensor_origins
        #breakpoint()
#        ###### MATMUL ############
#
#        bsz, orig_tgt_len, hidden_dim = x.shape
#        hidden_states = x.view(orig_tgt_len * bsz, hidden_dim)
#
#        embed_dim = hidden_dim
#
#        tgt_len, hidden_dim = hidden_states.size()
#        data_type = hidden_states.dtype
#        zero = torch.zeros((1,1), dtype = hidden_states.dtype, device = hidden_states.device)
#        decomp_factor = 12        
#
#        chunk_size = 16
#
#        breakpoint()
#        # Gate & Up proj ==============================
#        chunks = int(math.ceil(tgt_len/chunk_size))
#        assert(chunks != 0)
#
#        padded_rows = chunks * chunk_size
#        pad_num = padded_rows - tgt_len
#        
#        if pad_num > 0:
#            padding = torch.zeros((pad_num, hidden_dim), dtype = hidden_states.dtype, device = hidden_states.device) 
#            hidden_chunks = torch.cat((hidden_states, padding),dim=0)
#        else:
#            hidden_chunks = hidden_states
#
#        hidden_chunks = hidden_chunks.reshape(chunks, chunk_size, hidden_dim)
#        result = torch.zeros_like(hidden_chunks)
#
#        breakpoint()
#        ch_max = torch.max(hidden_chunks, dim=1, keepdim=True)[0] # chunks, 1, hidden_dim
#        ch_min = torch.min(hidden_chunks, dim=1, keepdim=True)[0]
#        ch_bias = torch.div(ch_max+ch_min,2)
#        h_ch_bias_cal = ch_bias
#
#        breakpoint()
#        ch_bias = ch_bias.to(output_tensor_origins.dtype)
#
#        gate_ch_bias = torch.matmul(ch_bias, output_tensor_origins.transpose(-1,-2)) # chunks, 1, out_dim
#    
#        hidden_chunks = hidden_chunks.clone() - ch_bias
#
#        h_tmax = torch.max(torch.abs(hidden_chunks), dim=-1)[0]  # chunks, chunk_size
#        h_tmax = torch.max(h_tmax, dim=-1)[0] # chunks
#        fc1_tmax_cal = h_tmax
#
#        thresholds=[]
#        for i in range(decomp_factor):
#            thresholds.append((h_tmax / (2 ** (decomp_factor - 1 - i))).unsqueeze(-1)) # chunks, 1
#
#        
#        h_cmax = torch.max(torch.abs(hidden_chunks), dim = -2)[0] # chunks, hidden_dim
#        fc1_cmax_cal = h_cmax
#
#        count = []
#        for i in range(decomp_factor):
#            #if fc1_group_index is None:
#            if i==0:
#                mask = (h_cmax <= thresholds[i]) #chunks, hidden_dim
#            else: 
#                mask = torch.logical_and((thresholds[i-1] < h_cmax), (h_cmax <= thresholds[i]))
#            
#            count.append(torch.sum(mask).item())
#            if count[i] == 0:
#                continue
#
#            mask = mask.unsqueeze(1).repeat(1, chunk_size, 1) #chunks, chunk_size, hidden_dim
#            scale = thresholds[i].unsqueeze(-1) / q_max #chunks, 1, 1
#            decomp_fp = torch.where(mask, hidden_chunks, zero)
#            decomp_i = sym_quant(decomp_fp, scale, q_bits)
#            result += sym_dequant(decomp_i, scale, dtype)
#
#
#        assert sum(count) == (embed_dim * chunks)
#    
#        result = torch.matmul(result, output_tensor) + gate_ch_bias
#        result = result.reshape(padded_rows, embed_dim)[:bsz * orig_tgt_len]
        ######################

        #import pdb; pdb.set_trace();
        result = mx_matmul(x, output_tensor, mx_specs=mx_specs_act, mode_config='aw')

        return result

    @staticmethod
    def backward(ctx, grad_out):
        x, W, A, B = ctx.saved_tensors
        mx_specs_act = ctx.mx_specs_act
        mx_specs_weight = ctx.mx_specs_weight
        scaling, fan_in_fan_out = ctx.other
        # l_scale, gs, g, Qn, Qp = ctx.other

        #w_q = Quantizer(W.transpose(0, 1) + A.transpose(0, 1) @ B.transpose(0, 1) * l_scale)  # (i, o)
        output_tensor = mx_matmul(A.transpose(0,1), B.transpose(0,1), mx_specs=mx_specs_weight)

        output_tensor = transpose(output_tensor, fan_in_fan_out) * scaling
        ## AB quantized before elementwise mult with scaling
        output_tensor = quantize_mx_op(
                                output_tensor,
                                mx_specs=mx_specs_weight,
                                elem_format=mx_specs_weight['w_elem_format'],
                                axes=[-1],
                                round=mx_specs_weight["round_output"]
                            )

        ## result quantized before elementwise accumulation with Weight
        ## weight is already quantized
        # output_tensor = quantize_mx_op(
                                # output_tensor,
                                # mx_specs=mx_specs_weight,
                                # elem_format=mx_specs_weight['w_elem_format'],
                                # axes=[-1],
                                # round=mx_specs_weight["round_output"]
                            # )
        output_tensor = output_tensor + W.transpose(0,1)

        # grad_in = grad_out @ w_q.transpose(1, 1)  # (i, o) -> (o, i)  # (1, s, o) @ (o, i) -> (1, s, i)
        grad_in = mx_matmul(grad_out, output_tensor.transpose(0, 1), mx_specs=mx_specs_act, mode_config='aw')

        # sub-option 1
        #grad_w = (x[0].transpose(0, 1)) @ grad_out[0]  # (s, i) -> (i, s) @ (s, o) -> (i, o)
        #grad_a = B.transpose(0, 1) @ grad_w.transpose(0, 1) * l_scale  # (r, o) @ (o, i) -> (r, i)
        #grad_b = grad_w.transpose(0, 1) @ A.transpose(0, 1) * l_scale  # (o, i) @ (i, r) -> (o, r)

        # sub-option 2
        #import pdb; pdb.set_trace();
        grad_w = mx_matmul(x[0].transpose(0, 1), grad_out[0], mx_specs=mx_specs_act, mode_config='aa')
        #grad_a = (B.transpose(0, 1) @ grad_out[0].transpose(0, 1)) @ (x[0].transpose(0, 1)) * l_scale  # (r, o) @ (o, i) -> (r, i)
        grad_a = mx_matmul(grad_w, B, mx_specs=mx_specs_act, mode_config='aw').transpose(0, 1) * scaling
        #grad_b = grad_out[0].transpose(0, 1) @ ((x[0].transpose(0, 1)) @ A.transpose(0, 1)) * l_scale  # (o, i) @ (i, r) -> (o, r)
        grad_b = mx_matmul(A, grad_w, mx_specs=mx_specs_act, mode_config='wa').transpose(0, 1) * scaling

        #import pdb; pdb.set_trace();

        return grad_in, None, None, grad_a, grad_b, None, None, None, None


def quant(
    input,
    weight,
    bias=None,
    lora_A=None,
    lora_B=None,
    scaling=None,
    fan_in_fan_out=None
):
    mx_en = int(os.environ.get('MX_EN'))
    mw_type = str(os.environ.get('MW_TYPE'))
    ma_type = str(os.environ.get('MA_TYPE'))
    custom_cuda = bool(os.environ.get('CUSTOM_CUDA'))
    bits = int(os.environ.get('MX_BITS'))

    if(mx_en == 1):
        mx_specs_matmul = {
            'scale_bits': 8,
            'w_elem_format': mw_type,
            'a_elem_format': mw_type,
            'w_elem_format_bp': mw_type,
            'a_elem_format_bp_os': mw_type,
            'a_elem_format_bp_ex': mw_type,
            'block_size': 32,
            'shared_exp_method' : 'max',
            'bfloat' : bits,
            'custom_cuda': custom_cuda,
            # For quantization-aware finetuning, do backward pass in FP32
            'quantize_backprop': True,

        }
        mx_specs_weight = finalize_mx_specs(mx_specs_matmul)

        mx_specs_linear = {
            'scale_bits': 8,
            'w_elem_format': mw_type,
            'a_elem_format': ma_type,
            'w_elem_format_bp': mw_type,
            'a_elem_format_bp_os': ma_type,
            'a_elem_format_bp_ex': ma_type,
            'block_size': 32,
            'shared_exp_method' : 'max',
            'bfloat' : bits,
            'custom_cuda': custom_cuda,
            # For quantization-aware finetuning, do backward pass in FP32
            'quantize_backprop': True,

        }
        mx_specs_act = finalize_mx_specs(mx_specs_linear)

    else :
        raise ValueError(
            f"mx enable error during LoRA weight merging"
        )

    weight = quantize_mx_op(
            weight,
            mx_specs=mx_specs_weight,
            elem_format=mx_specs_weight['w_elem_format'],
            axes=[-1],
            round=mx_specs_weight["round_output"]
        )

    #import pdb; pdb.set_trace()
    return LoRA_Quant.apply(input, weight, bias, lora_A, lora_B, scaling, mx_specs_weight, mx_specs_act, fan_in_fan_out)


