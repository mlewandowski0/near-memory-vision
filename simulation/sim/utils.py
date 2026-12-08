from typing import List

def pred_list_to_int(pred_list : List[int]) -> int:
    result = 0
    for i, val in enumerate(pred_list):
        if val:
            result |= (1 << i)
    return result

def pred_grid_to_int(pred_grid : List[List[int]]):
    ret = 0
    
    for y in range (len(pred_grid)):
        for x in range (len(pred_grid[y])):
            if pred_grid[y][x]:
                ret |= (1 << (y * len(pred_grid) + x))
    
    return ret

def build_word_from_int(value_list : List[int], bit : int) -> int:
    result = 0
    
    for i, val in enumerate(value_list):
        if (val >> bit) & 1:
            result |= (1 << i)
        
    return result

def arr_to_list_of_bins(arr : List[int]):
    
    return [bin(el) for el in arr]

def arr_to_formatted_bin_str(arr : List[int], bits_per_element : int = None):
    if bits_per_element is None:
        bits_per_element = max(arr).bit_length()
        
    ret_str = []
    for i in range(bits_per_element):
        
        formatted_str = ''.join(['1' if (el >> i) & 1 else '0' for el in arr])
        ret_str.append(formatted_str)
    
    return "\n".join(ret_str)
        
    