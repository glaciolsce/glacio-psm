import numpy as np

# the sole point of diffuse_record is to apply a moving average
# with gaussian windows of varying sizes
# nothing magic happening here -> out of "snow physics"
# in the future, this function should be renamed something like "gaussian_running_average"


    
def Diffuse_record_OLD(dX, sigma):
    # historic version implemented by MC
    #sigma = sigma/reso
    #sigma is given in units of the grid (1cm sigma on 1mm grid => sigma = 10)
    
    # a gaussian running window that works with variable lengths :-)

    # sigma should be given in index size

    n = len(dX);

    #Scale the diffusion length according to the resolution of the record. 
    #sigma = sigma/res;
    #sigma = sigma_e
    
    dX_diff = np.full(n,np.nan);

    # this is just a running window with varying kernel size
    # -> could be reimplemented with matrix operations
    for i in range(n):
        imax = np.ceil(5 * sigma[i]);
        ran = np.array(np.arange((i-imax),(i+imax+1),1),dtype=int);
        ran = ran[np.argwhere(np.logical_and(ran>=0,ran<n))];
        relran = i-ran;
        kernel = np.exp(-(relran)**2./(2.*sigma[i]**2));
        kernel = kernel/np.sum(kernel);
        rec = dX[ran];
        dX_diff[i] = np.nansum(rec*kernel); #<--- j'ai changé np.sum en np.nansum ici

    dX_diff = np.where(sigma == 0, dX, dX_diff)  # where sigma is zero, just restore the initial value

    return dX_diff

def Diffuse_record_1D(dX, sigma):
    #Diffuse_record_1D(dX,sigma,reso)
    # CLDS version June 2026
    
    # dX = d18O_interp.isel(x=X, y=Y)
    # sigma = sigma18[:, Y, X]
    # reso = 0.1

    # Scale the diffusion length according to the resolution of the record.
    #sigma = sigma / reso

    dX_diff = np.full(dX.shape, np.nan)
    # dX_diff = np.full(dX.shape, np.nan)
    if ~np.isnan(np.nanmean(dX[:])):

        # Trouver les indices des éléments non-NaN
        non_nan_indices = np.where(~np.isnan(dX))[0]

        # Trouver les indices de début et de fin de la séquence continue
        start_index = non_nan_indices[0]
        end_index = non_nan_indices[-1]

        # Extraire la partie continue du vecteur
        dX = dX[start_index:end_index]
        sigma = sigma[start_index:end_index]

        # dX = np.concatenate((dX, np.tile(np.nanmean(dX), (10 * np.floor(np.nanmax(sigma)), 1))[:, 0])) # Version upto 22/04/24
        # dX = np.array([dX.T, np.tile(np.nanmean(dX), (10 * int(np.floor(np.max(sigma))), 1))]).T #new from Chat GPT
        dX = np.concatenate((dX, np.squeeze(np.tile(np.nanmean(dX), (10 * int(np.floor(np.nanmax(sigma))), 1)))), 0)

        for i in range(sigma.shape[0]):
            # if ~np.isnan(sigma[i]) and ~np.isnan(dX[i]):
            imax = int(np.ceil(5 * sigma[i]))
            ran = np.arange(i - imax, i + imax + 1)
            # ran = list(range(i - imax, i + imax + 1))
            ran = ran[ran > 0]

#ici on vire les nan du kernel
            rec = dX[ran]
            ind_nan = np.isnan(rec)
            ran = ran[~ind_nan]

            relran = i - ran

            kernel = np.exp(- (relran ** 2.0) / (2.0 * sigma[i] ** 2.0))
            kernel = kernel / np.sum(kernel)
            rec = dX[ran]
            dX_diff[start_index + i] = np.sum(rec * kernel)

    return dX_diff



def Diffuse_record_1D_noloop(dX, sigma, N=5):
    # this version creates a table instantaneously and carries the sum in one step
    # however the creation of the table can be costly depending on the length of sigma
    # for sigma up to 10cm seems to be ok, then it grows exponentially
    # should be optimized later
    # it that case (diffusion of 1km long+ icecores and longer diffusion lengths)
    # it might be worth combining diffuse_record with a cm scale block average first
    # (or simply fallback to the for loop version)

    if dX.dtype != sigma.dtype:
        print('type dX = {0}, type sigma = {1}'.format(dX.dtype,sigma.dtype))
        
    assert dX.dtype == sigma.dtype

    #sigma = sigma/reso # meter to unitless
    
    dtype = dX.dtype

    n = len(dX)

    imax = int(N * max(sigma))

    relran = np.arange(-imax, imax + 1, dtype=dtype)
    
    sigma0 = np.array(sigma)

    sigma = np.where(sigma == 0, np.nan, sigma)  # ignore lines with sigma = 0 to avoid 1/0 error.

    ker = np.exp(- 1 / (2.0 * sigma[:, np.newaxis] ** 2) * (relran[np.newaxis, :] ** 2))

    z = np.zeros(imax, dtype=dtype)
    m = np.full(imax, np.nanmean(dX))
    # dY = np.concatenate([z,dX,z]) # zeros is just a fill value, there values are ignored by the kernel
    dY = np.concatenate([z, dX, m])  # add mean of right end -> approx. diffusion to below

    # dXX = np.full((n,2*imax+1),0.)
    # for i in range(n):
    #    dXX[i] = dY[i:i+2*imax+1]
    dXX = np.lib.stride_tricks.sliding_window_view(dY, 2 * imax + 1)

    # manage edge effects in kernel
    for i in range(0, imax):
        ker[i, :imax - i] = 0  # equivalent of the ran>0 step, to avoid dividing by a kernel too big at the TOP
        # ker[n-i-1,-imax+i:] = 0 #equivalent of the ran<n step, to avoid dividing by a kernel too big at the BOTTOM  # comment this if you are simulating diffusion from below

    norm = np.sum(ker, axis=1)

    dX_diff = np.sum(dXX * ker, axis=1) / norm
    
    dX_diff = np.where(sigma0 == 0., dX, dX_diff)  # where sigma is zero, just restore the initial value
    
    return dX_diff


def Diffuse_record_tiny(dX, sigma):
    # another version with a for loop, just more compact
    n = len(dX)

    dX_diff = np.array(dX)
    
    ind = np.arange(n)[sigma!=0.]
    
    for i in ind:

        imax = int(5 * sigma[i])+1
        
        ran = np.arange(max(i-imax,0),min(i+imax+1,n-1),1,dtype=int);
        
        relran = i-ran;
        
        kernel = np.exp(- (relran ** 2.0) / (2.0 * sigma[i] ** 2.0))
            
        dX_diff[i] = np.sum(dX[ran]*kernel)/ np.sum(kernel);
            
    return dX_diff