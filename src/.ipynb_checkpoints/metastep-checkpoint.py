from src.snow_physic import *
import src.isotopes as iso
import numpy as np
import scipy

def np_block_average(myArray, N=2):
    
    #provenance stack overflow
    #10 times faster than block averaging with scipy stats
    
    cum = np.cumsum(myArray,0)
    result = cum[N-1::N]/float(N)
    result[1:] = result[1:] - result[:-1]

    return result

def meta_step_bb(rho,R18Osnow,RDsnow,tprofile,dz,dt = 3600,vapscheme='default',ndiff=1.,alphamodel='Maj',blocksize=1,ntimesteps = 1):
    # bb a.k.a brigitte bardot or "by block"
    
    N = blocksize

    # discretize the timesteps
    
    dtf = dt/float(ntimesteps) # dt fine
    
    #totmvapexcess = np.full(rho.shape,0.)
    rho0 = np.array(rho)
    
    for i in range(ntimesteps):

        #start by block averaging the input arrays at N*dz = dzc (par ex. 1mm*10 = 1cm) resolution
        rhoc = np_block_average(rho,N)
        R18Osnowc = np_block_average(R18Osnow*rho,N)/rhoc
        RDsnowc = np_block_average(RDsnow*rho,N)/rhoc
        tprofilec = np_block_average(tprofile,N)
        dzc = dz*float(N)

        mvapexcessc,R18Ovapexcessc,RDvapexcessc = get_meta_flux(rhoc,R18Osnowc,RDsnowc,tprofilec,dzc,dtf,vapscheme,ndiff,alphamodel)
        
        mvapexcess = np.repeat(mvapexcessc,N)/float(N) # spread the mass change accross N subcells
        R18Ovapexcess = np.repeat(R18Ovapexcessc,N) # spread the isotopic ratio equaly
        RDvapexcess = np.repeat(RDvapexcessc,N)
    
        L = (len(rho)//N)*N # this is the length of rhoc
        
        Msnow0 = rho*dz
        
        Msnow = np.array(Msnow0)
        Msnow[:L] += mvapexcess
    
        R18Osnow = np.array(R18Osnow)
        R18Osnow[:L] = (R18Osnow[:L]*Msnow0[:L]+mvapexcess*R18Ovapexcess)/Msnow[:L]
    
        RDsnow = np.array(RDsnow)
        RDsnow[:L] = (RDsnow[:L]*Msnow0[:L]+mvapexcess*RDvapexcess)/Msnow[:L]
    
        rho = Msnow/dz

    return rho,R18Osnow,RDsnow,rho-rho0#mvapexcess

def meta_step_bb3(rho,R18Osnow,RDsnow,R17Osnow,tprofile,dz,dt = 3600,vapscheme='default',ndiff=1.,alphamodel='Maj',blocksize=1,ntimesteps = 1):
    # bb a.k.a brigitte bardot or "by block"
    
    N = blocksize

    # discretize the timesteps
    
    dtf = dt/float(ntimesteps) # dt fine
    
    #totmvapexcess = np.full(rho.shape,0.)
    rho0 = np.array(rho)
    
    for i in range(ntimesteps):

        #start by block averaging the input arrays at N*dz = dzc (par ex. 1mm*10 = 1cm) resolution
        rhoc = np_block_average(rho,N)
        
        R18Osnowc = np_block_average(R18Osnow*rho,N)/rhoc
        RDsnowc = np_block_average(RDsnow*rho,N)/rhoc
        R17Osnowc = np_block_average(R17Osnow*rho,N)/rhoc

        tprofilec = np_block_average(tprofile,N)
        dzc = dz*float(N)

        mvapexcessc,R18Ovapexcessc,RDvapexcessc, R17Ovapexcessc= get_meta_flux3(rhoc,R18Osnowc,RDsnowc,R17Osnowc,tprofilec,dzc,dtf,vapscheme,ndiff,alphamodel)
        
        mvapexcess = np.repeat(mvapexcessc,N)/float(N) # spread the mass change accross N subcells
        R18Ovapexcess = np.repeat(R18Ovapexcessc,N) # spread the isotopic ratio equaly
        RDvapexcess = np.repeat(RDvapexcessc,N)
        R17Ovapexcess = np.repeat(R17Ovapexcessc,N) # spread the isotopic ratio equaly

        L = (len(rho)//N)*N # this is the length of rhoc
        
        Msnow0 = rho*dz
        
        Msnow = np.array(Msnow0)
        Msnow[:L] += mvapexcess
    
        R18Osnow = np.array(R18Osnow)
        R18Osnow[:L] = (R18Osnow[:L]*Msnow0[:L]+mvapexcess*R18Ovapexcess)/Msnow[:L]
    
        RDsnow = np.array(RDsnow)
        RDsnow[:L] = (RDsnow[:L]*Msnow0[:L]+mvapexcess*RDvapexcess)/Msnow[:L]
        
        R17Osnow = np.array(R17Osnow)
        R17Osnow[:L] = (R17Osnow[:L]*Msnow0[:L]+mvapexcess*R17Ovapexcess)/Msnow[:L]
    
        rho = Msnow/dz

    return rho,R18Osnow,RDsnow,R17Osnow,rho-rho0#mvapexcess