import datetime as dt
import numpy as np
import pandas as pd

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

def convert_to_datetime(timestamp_dates):
    #from timestamp
    res = dt.datetime(1900, 1, 1)
    if ~np.isnan(timestamp_dates):
        res = dt.datetime.fromtimestamp(float(timestamp_dates))
    return res

convert_to_datetime_vectorize = np.vectorize(convert_to_datetime)

def convert_to_datetime_vect(vector):

    return convert_to_datetime_vectorize(vector)

def datetime_to_decimal_year(datetimes):
    year = datetimes.year
    start_of_year = pd.to_datetime(str(year) + '-01-01')
    start_next_year = pd.to_datetime(str((year + 1)) + '-01-01')
    decimal_year = year + (datetimes - start_of_year) / (start_next_year - start_of_year)
    return decimal_year

convert_to_decimalyear_vectorize = np.vectorize(datetime_to_decimal_year)

def convert_to_decimalyear_vect(vector):
    return convert_to_decimalyear_vectorize(vector)

def seconds_to_date(array):
    return np.datetime64('1970-01-01')+np.int64(array*1e9).astype('timedelta64[ns]')

def moving_average_nan(x, window):
    kernel = np.ones(window)

    sum_x = np.convolve(x, kernel, mode='same')
    count = np.convolve(np.ones_like(x), kernel, mode='same')

    return sum_x / count


def get_monthind(time):


    # input: time in seconds since 1970

    # To be strictly correct for 400ky simulations one should
    # use some kind of astronomical library to get the right seasonality with orbital parameter drifts
    # for now, just a quick and dirty version

    # alternatively, the PSM should be coded in years with seasonal effects
    # managed in the same way as we do for daily effects (mean seasonal effect)
    
    # from time given as seconds from 1970, gives the month of the corresponding date
    # number of seconds in 400 years in the gregorian calendar (2000-2399)
    # = 400*seconds in one years minus the "non gap year" days of 2100,2200,2300, etc...

    secondsin400years = int(365.25 * 400 * 24 * 3600 - 3 * 24 * 3600)

    timemodulo = time % secondsin400years
    # return timemodulo
    datemodulo = np.datetime64('1970-01-01') + (timemodulo).astype('timedelta64[s]')
    monthind = pd.DatetimeIndex(datemodulo).month.values - 1

    return monthind