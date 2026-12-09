import torch

"""
This is the fundamentals of linear quantization.
It demonstrates how to calculate the scale, zero-point,
and how to quantize and dequantize.
"""

def calculate_scale_and_zero_point(tensor, dtype=torch.int8):
    q_min, q_max = torch.iinfo(dtype).min, torch.iinfo(dtype).max
    r_min, r_max = tensor.min().item(), tensor.max().item()

    if r_min == r_max:
        return 1.0, max(q_min, min(q_max, int(round(q_min - r_min))))

    scale = (r_max - r_min) / (q_max - q_min)

    zero_point = q_min - (r_min / scale)

    # clip the zero_point
    if zero_point < q_min:
        zero_point = q_min
    elif zero_point > q_max:
        zero_point = q_max
    else:
        # round and cast to int
        zero_point = int(round(zero_point))
    
    return scale, zero_point


def quantize(tensor, scale, zero_point, dtype=torch.int8):
    q_min, q_max = torch.iinfo(dtype).min, torch.iinfo(dtype).max
    quantized_tensor = torch.round(tensor / scale + zero_point)
    quantized_tensor = torch.clamp(quantized_tensor, q_min, q_max).to(dtype)
    return quantized_tensor

def dequantize(q_tensor, scale, zero_point):
    dequantized_tensor = (q_tensor.to(torch.float32) - zero_point) * scale
    return dequantized_tensor


if __name__ == "__main__":
    
    # get a random matrix in tensor
    original_tensor = torch.randn(3, 4)
    scale, zero_point = calculate_scale_and_zero_point(original_tensor)
    # quantize and dequantize the matrix
    quantized_tensor = quantize(original_tensor, scale, zero_point)
    dequantized_tensor = dequantize(quantized_tensor, scale, zero_point)
    # calculate the errors between the origin and dequantized tensor
    absolute_error = torch.abs(original_tensor - dequantized_tensor)

    print(f"Original tensor:\n{original_tensor}")
    print(f"\nQuantized tensor:\n{quantized_tensor}")
    print(f"\nDequantized tensor:\n{dequantized_tensor}")
    print(f"\nAbsolute error:\n{absolute_error}")
    print(f"\nMean absolute error: {absolute_error.mean().item():.6f}")
    print(f"Maximum absolute error: {absolute_error.max().item():.6f}")

    