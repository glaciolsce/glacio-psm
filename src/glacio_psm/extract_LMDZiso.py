import pickle
import xarray as xr

#===============================================================
def delta_from_q(iso, qiso, qtot):
    Rsmow = {'18O': 2005.2e-6, 'D': 155.76e-6}
    """
    return delta for isotope "iso"
    :param iso: string, '18O' or 'D'
    :param qiso: array, in kg kg-1 or kg m-2
    :param qtot: array, in kg kg-1 or kg m-2
    :return: delta, unity
    """
    Riso = qiso / qtot
    delta = (Riso / Rsmow[iso] - 1.) * 1000.
    return delta

#===============================================================
# Loading data
#===============================================================
#Model output

def extract_and_save(model_path, path_outputs):

    # prec : prec daily (in kg m-2 day-1)
    prec_LMDZ = xr.open_mfdataset(model_path + 'precip_LMDZiso_UVT12h_*_histday_ANT.nc')['precip']
    prec_LMDZ = prec_LMDZ.rename({'time_counter': 'time'})
    prec_LMDZ = prec_LMDZ.drop_vars('time_centered')



    # sp : mean surface pressure (in hPa)
    sp_LMDZ = xr.open_mfdataset(model_path + 'psol_LMDZiso_UVT12h_*_histday_ANT.nc')['psol']
    sp_LMDZ = sp_LMDZ.rename({'time_counter': 'time'})
    sp_LMDZ = sp_LMDZ.drop_vars('time_centered')
    sp_LMDZ = sp_LMDZ / 100
    # sp_LMDZ = sp_LMDZ.mean(dim='time')

    sp_LMDZ.to_netcdf(path_outputs + "sp_LMDZ.nc", engine="netcdf4")

    del sp_LMDZ
    # temp : surface air temperature daily (in K)
    temp_LMDZ = xr.open_mfdataset(model_path + 'tsol_LMDZiso_UVT12h_*_histday_ANT.nc')['tsol']
    temp_LMDZ = temp_LMDZ.rename({'time_counter': 'time'})
    temp_LMDZ = temp_LMDZ.drop_vars('time_centered')

    temp_LMDZ.to_netcdf(
        path_outputs + "tsol_LMDZ.nc",
        encoding={
            "tsol": {
                "zlib": True,  # Active la compression
                "complevel": 5,  # Niveau de compression (1-9)
                "chunksizes": (30, 48, 144)  # Taille des chunks (voir section suivante)
            }
        },
        engine="netcdf4"  # Utilise le format NetCDF4 (plus efficace)
    )
    del temp_LMDZ

    temp_LMDZ = xr.open_mfdataset(model_path + 't2m_LMDZiso_UVT12h_*_histday_ANT.nc')['t2m']
    temp_LMDZ = temp_LMDZ.rename({'time_counter': 'time'})
    temp_LMDZ = temp_LMDZ.drop_vars('time_centered')

    temp_LMDZ.to_netcdf(
        path_outputs + "t2m_LMDZ.nc",
        encoding={
            "t2m": {
                "zlib": True,  # Active la compression
                "complevel": 5,  # Niveau de compression (1-9)
                "chunksizes": (30, 48, 144)  # Taille des chunks (voir section suivante)
            }
        },
        engine="netcdf4"  # Utilise le format NetCDF4 (plus efficace)
    )
    del temp_LMDZ

    precipd18 = xr.open_mfdataset(model_path + 'precipH218O_LMDZiso_UVT12h_*_histday_ANT.nc')['precipH218O']
    precipd18 = precipd18.rename({'time_counter': 'time'})
    precipd18 = delta_from_q('18O', precipd18, prec_LMDZ.where(prec_LMDZ >= 0.1e-6))
    precipd18 = precipd18.drop_vars('time_centered')
    precipd18 = precipd18.rename('precipd18')

    precipd18.to_netcdf(
        path_outputs + "precipd18_LMDZ.nc",
        encoding={
            "precipd18": {
                "zlib": True,  # Active la compression
                "complevel": 5,  # Niveau de compression (1-9)
                "chunksizes": (30, 48, 144)  # Taille des chunks (voir section suivante)
            }
        },
        engine="netcdf4"  # Utilise le format NetCDF4 (plus efficace)
    )

    del precipd18

    precipdD_LMDZ = xr.open_mfdataset(model_path + 'precipHDO_LMDZiso_UVT12h_*_histday_ANT.nc')['precipHDO']
    precipdD_LMDZ = precipdD_LMDZ.rename({'time_counter': 'time'})
    precipdD_LMDZ = delta_from_q('D', precipdD_LMDZ, prec_LMDZ.where(prec_LMDZ >= 0.1e-6))
    precipdD_LMDZ = precipdD_LMDZ.drop_vars('time_centered')
    precipdD_LMDZ = precipdD_LMDZ.rename('precipdD')

    precipdD_LMDZ.to_netcdf(
        path_outputs + "precipdD_LMDZ.nc",
        encoding={
            "precipdD": {
                "zlib": True,  # Active la compression
                "complevel": 5,  # Niveau de compression (1-9)
                "chunksizes": (30, 48, 144)  # Taille des chunks (voir section suivante)
            }
        },
        engine="netcdf4"  # Utilise le format NetCDF4 (plus efficace)
    )

    del precipdD_LMDZ

    # passage en kg.m2.day-1
    prec_LMDZ = prec_LMDZ * (24 * 60 * 60)

    prec_LMDZ.to_netcdf(
        path_outputs + "prec_LMDZ.nc",
        encoding={
            "precip": {
                "zlib": True,  # Active la compression
                "complevel": 5,  # Niveau de compression (1-9)
                "chunksizes": (30, 48, 144)  # Taille des chunks (voir section suivante)
            }
        },
        engine="netcdf4"  # Utilise le format NetCDF4 (plus efficace)
    )
    #========================================================
    #Saving data:
    #========================================================




    return print('Data extraction from netcdf: done')