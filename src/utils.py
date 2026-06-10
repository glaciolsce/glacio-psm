import numpy as np

def np_block_average(myArray, N=2):
    
    #provenance stack overflow
    #10 times faster than block averaging with scipy stats
    
    cum = np.cumsum(myArray,0)
    result = cum[N-1::N]/float(N)
    result[1:] = result[1:] - result[:-1]

    return result