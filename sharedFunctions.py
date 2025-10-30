import numpy as np

def compute_s_tilde(k_array, lam, Dp, sigma, kappa0, phi0, h0):
    """
    Compute \tilde{s}(\tilde{k}) for an array of \tilde{k} values.

    Parameters:
    k_array : numpy array
        Array of \tilde{k} values
    lam : float
    Dp : float
    sigma : float
    kappa0 : float
    phi0 : float
    h0 : float

    Returns:
    s_tilde_plus, s_tilde_minus : numpy arrays
        The two possible values for \tilde{s}(\tilde{k})
    """
    A_tilde = (lam ** 2 * Dp) / (sigma * kappa0)

    B_tilde = ((lam ** 2 / (sigma * kappa0)) * k_array ** 2 + 1 / sigma +
               (lam ** 2 * Dp * phi0 / (sigma * kappa0)) * (h0 * k_array ** 2 + k_array ** 4) +
               (sigma * phi0 * Dp) / kappa0)

    C_tilde = (phi0 / sigma) * (h0 * k_array ** 2 + k_array ** 4) * (
                (lam ** 2 / kappa0) * k_array ** 2 + 1) +(sigma * phi0 / kappa0) * k_array ** 2


    discriminant = B_tilde ** 2 - 4 * A_tilde * C_tilde

    # Ensure the discriminant is non-negative (avoid complex numbers)
    discriminant = np.maximum(discriminant, 0)

    sqrt_discriminant = np.sqrt(discriminant)

    s_tilde_plus = (-B_tilde + sqrt_discriminant) / (2 * A_tilde)
    s_tilde_minus = (-B_tilde - sqrt_discriminant) / (2 * A_tilde)

    return s_tilde_plus, s_tilde_minus

def compute_kroot(lam, sigma, kappa0,h0):

    b=h0+kappa0/lam**2
    c=h0*kappa0/lam**2+sigma**2/lam**2

    kplus=np.sqrt(-b/2+np.sqrt(b**2-4*c)/2)
    kminus = np.sqrt(-b / 2 - np.sqrt(b ** 2 - 4 * c) / 2)

    return kplus, kminus

def compute_S11(k_array, lam, sigma, kappa0, h0):
    numerator=lam**2*k_array**2+kappa0
    denominator=(h0+k_array**2)*(lam**2*k_array**2+kappa0)+sigma**2
    S11=numerator/denominator
    return S11