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

def extract_and_save(path_model_outputs, path_topography):

    # prec : prec daily (in kg m-2 day-1)
    prec_LMDZ = xr.open_mfdataset(path_model_outputs + 'precip_LMDZiso_UVT12h_*_histday_ANT.nc')['precip']
    prec_LMDZ = prec_LMDZ.rename({'time_counter': 'time'})
    prec_LMDZ = prec_LMDZ.drop_vars('time_centered')

    # sp : mean surface pressure (in hPa)
    sp_LMDZ = xr.open_mfdataset(path_model_outputs + 'psol_LMDZiso_UVT12h_*_histday_ANT.nc')['psol']
    sp_LMDZ = sp_LMDZ.rename({'time_counter': 'time'})
    sp_LMDZ = sp_LMDZ.drop_vars('time_centered')
    sp_LMDZ = sp_LMDZ / 100
    sp_LMDZ = sp_LMDZ.mean(dim='time')

    # temp : surface air temperature daily (in K)
    temp_LMDZ = xr.open_mfdataset(path_model_outputs + 'tsol_LMDZiso_UVT12h_*_histday_ANT.nc')['tsol']
    temp_LMDZ = temp_LMDZ.rename({'time_counter': 'time'})
    temp_LMDZ = temp_LMDZ.drop_vars('time_centered')

    precipd18 = xr.open_mfdataset(path_model_outputs + 'precipH218O_LMDZiso_UVT12h_*_histday_ANT.nc')['precipH218O']
    precipd18 = precipd18.rename({'time_counter': 'time'})
    precipd18 = delta_from_q('18O', precipd18, prec_LMDZ.where(prec_LMDZ >= 0.1e-6))
    precipd18 = precipd18.drop_vars('time_centered')

    precipdD_LMDZ = xr.open_mfdataset(path_model_outputs + 'precipHDO_LMDZiso_UVT12h_*_histday_ANT.nc')['precipHDO']
    precipdD_LMDZ = precipdD_LMDZ.rename({'time_counter': 'time'})
    precipdD_LMDZ = delta_from_q('D', precipdD_LMDZ, prec_LMDZ.where(prec_LMDZ >= 0.1e-6))
    precipdD_LMDZ = precipdD_LMDZ.drop_vars('time_centered')

    # passage en kg.m2.day-1
    prec_LMDZ = prec_LMDZ * (24 * 60 * 60)

    #========================================================
    #Mask ocean:
    #========================================================
    # path_model_outputs = 'C:/Users/cleroy/Documents/donnees_temp/'
    mask_ocean = xr.open_mfdataset(path_model_outputs + 'pourc_lic_LMDZ6iso-nd144climato_201608_day_ANT.nc')['pourc_lic'].mean('time_counter')
    mask_ocean = mask_ocean > 0
    mask_ocean = mask_ocean.assign_coords(lon=(mask_ocean.lon + 180) % 360 - 180)
    mask_ocean = mask_ocean.transpose('lon', 'lat')

    #========================================================
    #elevation:
    #========================================================

    file_path_surface_height = path_topography + 'Antarctica_topo_data_Timmermann.nc'
    elevation = xr.open_dataset(file_path_surface_height)

    #========================================================
    #Saving data:
    #========================================================

    with open('prec_LMDZ',
              'wb') as fichier:
        # Enregistrer le DataFrame dans le fichier
        pickle.dump(prec_LMDZ, fichier)

    with open('sp_LMDZ',
              'wb') as fichier:
        # Enregistrer le DataFrame dans le fichier
        pickle.dump(sp_LMDZ, fichier)

    with open('temp_LMDZ',
              'wb') as fichier:
        # Enregistrer le DataFrame dans le fichier
        pickle.dump(temp_LMDZ, fichier)

    with open('precipd18_LMDZ',
              'wb') as fichier:
        # Enregistrer le DataFrame dans le fichier
        pickle.dump(precipd18, fichier)

    with open('precipdD_LMDZ',
              'wb') as fichier:
        # Enregistrer le DataFrame dans le fichier
        pickle.dump(precipdD_LMDZ, fichier)

    with open('mask_ocean_LMDZ',
              'wb') as fichier:
        # Enregistrer le DataFrame dans le fichier
        pickle.dump(mask_ocean, fichier)

    with open('elevation',
              'wb') as fichier:
        # Enregistrer le DataFrame dans le fichier
        pickle.dump(elevation, fichier)

    return print('from netcdf to pickel: done')
