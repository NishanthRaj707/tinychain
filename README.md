# TinyChain

TinyChain is a zero-allocation ANSI C99 dispatch library that maps 1D Edge AI model output tensors directly to hardware action callbacks using 1:1 index routing, consecutive-frame hysteresis, and state latching. Designed for bare-metal microcontrollers and Real-Time Operating Systems (RTOS), it executes in-place without dynamic heap memory allocation or intermediate tensor buffers.

## Problem Statement

* **Tight Peripheral Coupling:** Manual `if-else` branching and imperative `argmax` loops tightly couple raw model output tensor indices to hardware driver calls inside the application super-loop.
* **Actuator Signal Chatter:** Marginal probability oscillations across successive inference cycles cause rapid, uncontrolled toggling of mechanical relays, GPIO lines, and motor drivers near threshold boundaries.
* **Dynamic Memory Overhead:** Dynamic memory allocation (`malloc`/`free`) and intermediate floating-point staging buffers introduce non-deterministic execution latency, heap fragmentation risks, and unnecessary SRAM consumption on resource-constrained microcontrollers.

## Quickstart Example

The following self-contained ANSI C99 example configures a 4-output quantized int8 model tensor and dispatches callbacks based on threshold, argmax, and continuous range conditions:

```c
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include "tinychain.h"

/* Hardware actuation callbacks */
static void on_vibration_alert(uint16_t idx, float val, void *ctx) {
    (void)idx; (void)val;
    uint32_t pin = *(uint32_t *)ctx;
    (void)pin; /* Trigger alarm GPIO */
}

static void on_gesture_detected(uint16_t idx, float val, void *ctx) {
    (void)idx; (void)val;
    uint32_t pin = *(uint32_t *)ctx;
    (void)pin; /* Toggle status LED */
}

static void on_pwm_update(uint16_t idx, float val, void *ctx) {
    (void)idx;
    uint32_t channel = *(uint32_t *)ctx;
    (void)channel; (void)val; /* Adjust PWM duty cycle */
}

#define TENSOR_LEN 4U

static uint32_t relay_pin = 12U;
static uint32_t led_pin   = 13U;
static uint32_t pwm_ch    = 1U;

/* 1:1 index routing table */
static tc_node_t rules[TENSOR_LEN] = {
    [0] = TC_NODE_BINARY(0.80f, 2U, true, on_vibration_alert, &relay_pin),
    [1] = TC_NODE_IGNORE,
    [2] = TC_NODE_ARGMAX(0.70f, 3U, true, on_gesture_detected, &led_pin),
    [3] = TC_NODE_RANGE(0.0f, 100.0f, 1U, on_pwm_update, &pwm_ch)
};

int main(void) {
    tc_handle_t handle;
    int8_t tensor_output[TENSOR_LEN] = { -80, 105, -120, 95 };

    /* Initialize handle with quantization parameters (scale = 0.0078125, zero_point = -128) */
    tc_status_t status = TC_INIT_I8(&handle, tensor_output, 0.0078125f, -128, rules, TENSOR_LEN);
    if (status != TC_OK) {
        return (int)status;
    }

    /* Inference super-loop */
    for (uint32_t cycle = 0U; cycle < 10U; cycle++) {
        /* Run inference engine to update tensor_output, then evaluate */
        tc_run(&handle);
    }

    return 0;
}
```

Compile with standard GCC flags:
```bash
gcc -std=c99 -Wall -Wextra -Wconversion -Iinclude src/tinychain.c app.c -o app -lm
```

## Public API Reference

### Public Functions

#### `tc_init`
```c
tc_status_t tc_init(tc_handle_t *h, const void *tensor_ptr, tc_dtype_t dtype, float scale, int32_t zero_point, tc_node_t *nodes_array, uint16_t num_nodes);
```
* `h`: Pointer to caller-allocated `tc_handle_t` instance.
* `tensor_ptr`: Pointer to model output tensor buffer.
* `dtype`: Tensor element data type (`TC_DTYPE_F32` or `TC_DTYPE_I8`).
* `scale`: Quantization scale factor (must be $> 0.0$ for quantized models; ignored for F32).
* `zero_point`: Quantization zero-point offset (ignored for F32).
* `nodes_array`: Pointer to caller-allocated static `tc_node_t` rule array.
* `num_nodes`: Number of elements in `nodes_array` and `tensor_ptr` (must match tensor dimension).
* **Return Value:** `TC_OK` (0) on success; `TC_ERR_NULL_PTR` (-1) if any pointer is NULL; `TC_ERR_INVALID_CFG` (-2) if parameters or bounds are invalid.

#### `tc_run`
```c
tc_status_t tc_run(tc_handle_t *h);
```
* `h`: Pointer to initialized `tc_handle_t` instance.
* **Return Value:** `TC_OK` (0) on success; `TC_ERR_NULL_PTR` (-1) if handle, tensor, or rule table is NULL.

#### `tc_reset`
```c
tc_status_t tc_reset(tc_handle_t *h);
```
* `h`: Pointer to initialized `tc_handle_t` instance.
* **Return Value:** `TC_OK` (0) on success; `TC_ERR_NULL_PTR` (-1) if handle or rule table is NULL.

### Initialization Macros

* `TC_INIT_F32(handle_ptr, tensor_ptr, nodes_arr, count)`: Initializes handle for a 32-bit float tensor with unit scale (`1.0f`) and zero offset (`0`).
* `TC_INIT_I8(handle_ptr, tensor_ptr, scale_val, zero_pt, nodes_arr, count)`: Initializes handle for a signed 8-bit quantized tensor with explicit scale and zero point.
* `TC_INIT_TFLM_F32(handle_ptr, tflm_tensor_ptr, nodes_arr, count)`: Extracts floating-point buffer pointer from a TensorFlow Lite for Microcontrollers `TfLiteTensor*`.
* `TC_INIT_TFLM_I8(handle_ptr, tflm_tensor_ptr, nodes_arr, count)`: Extracts int8 buffer pointer, scale, and zero point from a TensorFlow Lite for Microcontrollers `TfLiteTensor*`.

## Condition Operators & Rule Macros

| Condition Enum | Rule Macro | Mathematical Evaluation | Dispatch Behavior |
| :--- | :--- | :--- | :--- |
| `TC_OP_DISABLED` | `TC_NODE_IGNORE` | None | Evaluation bypassed for this index |
| `TC_OP_GREATER` | `TC_NODE_BINARY(thresh, streak, latch, fn, ctx)` | `val > thresh` | Dispatches when upper threshold is met |
| `TC_OP_LESSER` / `TC_OP_LESS` | `TC_NODE_DROP(thresh, streak, latch, fn, ctx)` | `val < thresh` | Dispatches when lower threshold is met |
| `TC_OP_RANGE` | `TC_NODE_RANGE(min_v, max_v, streak, fn, ctx)` | `min_v <= val <= max_v` | Continuous proportional dispatch (`latch = false`) |
| `TC_OP_ARGMAX` | `TC_NODE_ARGMAX(min_conf, streak, latch, fn, ctx)` | `idx == argmax(tensor) && val >= min_conf` | Dispatches if node is global tensor maximum |

### Rule Parameter Definition: `TC_NODE_ARGMAX`

```c
TC_NODE_ARGMAX(min_conf, streak, latch, fn, ctx)
```
* `min_conf`: Minimum floating-point confidence threshold required for the competitive maximum to be accepted.
* `streak`: Number of consecutive positive inference frames required before triggering callback execution.
* `latch`: Boolean flag (`true` executes callback once until condition clears; `false` executes continuously every frame).
* `fn`: Function pointer matching `void (*tc_node_cb)(uint16_t node_id, float val, void *user_data)`.
* `ctx`: User-defined hardware context pointer (`void *`) forwarded directly to the callback.

## Repository Layout & License

```
tinychain/
├── include/tinychain.h    # Public API declarations, operator enums, and static rule macros
├── src/tinychain.c        # In-place dequantization, argmax scanning, and dispatch engine
└── LICENSE                # GNU General Public License v3.0 (GPL-3.0)
```

TinyChain is licensed under the GNU General Public License v3.0. See [LICENSE](LICENSE) for terms.
