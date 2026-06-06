def R_to_delta(R, iso):
    R_VSMOW = {'18O': 2005.2 * 10 ** (-6),
               '17O': 379.9 * 10 ** (-6),
               'D': 155.76 * 10 ** (-6),
               }

    delta = (R / R_VSMOW[iso] - 1) * 1000

    return delta


def delta_to_R(delta, iso):
    R_VSMOW = {'18O': 2005.2 * 10 ** (-6),
               '17O': 379.9 * 10 ** (-6),
               'D': 155.76 * 10 ** (-6),
               }

    # delta = (R/R_VSMOW[iso]-1)*1000
    R = (delta / 1000 + 1) * R_VSMOW[iso]

    return R