#include "tinychain.h"

static inline float tc_read_val(tc_handle_t *h, uint16_t idx)
{
    switch((tc_dtype_t)h->dtype)
    {
        case TC_DTYPE_F32:
            return h->tensor.flt32[idx];
        case TC_DTYPE_I8:
            return ((float)((int32_t)h->tensor.i8[idx] - h->zero_point)) * h->scale;
        default:
            return 0.0f;
    }
}

static inline bool tc_check_op(tc_node_t *n, uint16_t node_idx, float val, uint16_t max_idx)
{
    switch((tc_op_t)n->op)
    {
        case TC_OP_GREATER:
            return (val > n->threshold_min);
        case TC_OP_LESSER:
            return (val < n->threshold_min);
        case TC_OP_RANGE:
            return ((val >= n->threshold_min) && (val <= n->threshold_max));
        case TC_OP_ARGMAX:
            return (node_idx == max_idx) && (val >= n->threshold_min);
        default:
            return false;
    }
}

tc_status_t tc_reset(tc_handle_t *h)
{
    if(h == NULL || h->nodes == NULL)
    {
        return TC_ERR_NULL_PTR;
    }
    
    for (size_t i = 0U; i < h->node_count; i++) {
        h->nodes[i]._current_streak = 0U;
        h->nodes[i]._has_fired      = false;
    }

    h->_last_argmax_idx = TC_INDEX_NONE;
    return TC_OK;
}

tc_status_t tc_init(tc_handle_t *h,
                    const void *tensor_ptr,
                    tc_dtype_t dtype,
                    float scale,
                    int32_t zero_point,
                    tc_node_t *nodes_array,
                    uint16_t num_nodes)
{
    if(h == NULL || tensor_ptr == NULL || nodes_array == NULL)
    {
        return TC_ERR_NULL_PTR;
    }

    if (num_nodes == 0U) {
        return TC_ERR_INVALID_CFG;
    }

    if (dtype != TC_DTYPE_F32 && dtype != TC_DTYPE_I8) {
        return TC_ERR_INVALID_CFG;
    }

    if (dtype != TC_DTYPE_F32 && (!(scale > 0.0f) || isinf(scale))) {
        return TC_ERR_INVALID_CFG;
    }

    h->nodes            = nodes_array;
    h->tensor.raw       = tensor_ptr;
    h->dtype            = (uint8_t)dtype;
    h->scale            = scale;
    h->zero_point       = zero_point;
    h->node_count       = num_nodes;
    h->_eval_cycles     = 0U;
    h->_last_argmax_idx = TC_INDEX_NONE;
    h->_has_argmax      = false;

    for(uint16_t i = 0U; i < num_nodes; i++)
    {
        tc_node_t *n = &nodes_array[i];

        n->_current_streak = 0U;
        n->_has_fired      = false;

        if(n->op != (uint8_t)TC_OP_DISABLED)
        {
            if(n->op > (uint8_t)TC_OP_RANGE)
            {
                return TC_ERR_INVALID_CFG;
            }

            if(isnan(n->threshold_min) || isnan(n->threshold_max) ||
               isinf(n->threshold_min) || isinf(n->threshold_max))
            {
                return TC_ERR_INVALID_CFG;
            }

            if(n->required_streak == 0U)
            {
                n->required_streak = 1U;
            }

            if(n->op == (uint8_t)TC_OP_RANGE && (n->threshold_min > n->threshold_max))
            {
                return TC_ERR_INVALID_CFG;
            }

            if(n->op == (uint8_t)TC_OP_ARGMAX)
            {
                h->_has_argmax = true;
            }
        }
    }

    return TC_OK;
}

static inline int tc_update_state(tc_node_t *n, uint16_t node_idx, float val)
{
    if(n->_current_streak < n->required_streak)
    {
        n->_current_streak++;
    }

    if(n->_current_streak >= n->required_streak)
    {
        if(!n->latch_once || !n->_has_fired)
        {
            n->_has_fired = true;
            if(n->callback != NULL)
            {
                n->callback(node_idx, val, n->user_ctx);
                return 1;
            }
        }
    }
    return 0;
}

tc_status_t tc_run(tc_handle_t *h)
{
    if(h == NULL || h->tensor.raw == NULL || h->nodes == NULL)
    {
        return TC_ERR_NULL_PTR;
    }
    
    uint16_t max_idx = 0U;

    if(h->_has_argmax && h->node_count > 0U){
        float max_val = tc_read_val(h, 0U);
        for(size_t i = 1U; i < h->node_count; i++)
        {
            float v = tc_read_val(h, (uint16_t)i);
            if(v > max_val)
            {
                max_val = v;
                max_idx = (uint16_t)i;
            }
        }
        h->_last_argmax_idx = max_idx;
    }

    for(size_t i = 0U; i < h->node_count; i++)
    {
        tc_node_t *n = &(h->nodes[i]);

        if(n->op == (uint8_t)TC_OP_DISABLED)
        {
            continue;
        }

        float val = tc_read_val(h, (uint16_t)i);
        if(tc_check_op(n, (uint16_t)i, val, max_idx))
        {
            tc_update_state(n, (uint16_t)i, val);
        }
        else{
            n->_current_streak = 0U;
            n->_has_fired      = false;
        }
    }
    h->_eval_cycles++;
    return TC_OK;
}
