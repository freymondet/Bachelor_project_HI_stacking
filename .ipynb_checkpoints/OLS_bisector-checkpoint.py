#!/usr/bin/env python
# coding: utf-8

# In[1]:
from scipy.optimize import curve_fit


def ols_bisector_failure(func, xdat, ydat, p0xony, p0yonx, linx, liny):
    """ols bisector fit"""
    from scipy.optimize import curve_fit
    import numpy as np


    #using xdat as x, ydat as y
    popt1, pcov1 = curve_fit(func, xdat, ydat, p0=p0xony)
    afit1, bfit1 = popt1
    aerr1, berr1 = np.sqrt(pcov1.diagonal())

    #using ydat as x, xdat as y
    popt2, pcov2 = curve_fit(func, ydat, xdat, p0=p0yonx)
    ainv2, binv2 = popt2
    aerr2, berr2 = np.sqrt(pcov2.diagonal())

    afit2 = 1/ainv2    
    afit2err = np.sqrt( ( -aerr2/(ainv2**2) )**2 )
    bfit2 = -binv2/ainv2
    bfit2err = np.sqrt( (-1/ainv2 * berr2)**2 + (binv2/ainv2**2 * aerr2)**2 )

    a_bisect = 1/2 * (afit1 + afit2)
    a_bisect_err = np.sqrt( (1/2 * aerr1)**2 + (1/2 * afit2err)**2 )
    b_bisect = 1/2 * (bfit1 + bfit2)
    b_bisect_err = np.sqrt( (1/2 * berr1)**2 + (1/2 * bfit2err)**2 )

    #variance of the slope
    Sxx = np.sum( (xdat - np.mean(xdat))**2 )
    Sxy = np.sum( (xdat - np.mean(xdat))*(ydat - np.mean(ydat)) )
    
    beta1 = afit1
    beta2 = afit2
    beta3 = a_bisect
    #beta4 = 1/2 * ( (beta2-beta1**(-1)) + np.sign(Sxy) * np.sqrt(4+ (beta2 - beta1**(-1))**2) )

    var_beta1 = aerr1**2
    var_beta1 = (1/Sxx**2) * np.sum((xdat - np.mean(xdat))**2 * ((ydat - np.mean(ydat)) - beta1*(xdat - np.mean(xdat)))**2)
    var_beta2 = afit2err**2
    var_beta2 = (1/Sxy**2) * np.sum((ydat - np.mean(ydat))**2 * ((ydat - np.mean(ydat)) - beta2*(xdat - np.mean(xdat)))**2)
    
    cov_beta1beta2 = (beta1*Sxx**2)**(-1) * np.sum( (xdat-np.mean(xdat))*(ydat-np.mean(ydat))*(ydat-np.mean(ydat)-beta1*(xdat-np.mean(xdat)))*
                                                   (ydat-np.mean(ydat)-beta2*(xdat-np.mean(xdat))) )
    cov_beta1beta2 = (beta1/Sxx**2) * np.sum((xdat - np.mean(xdat)) * (ydat - np.mean(ydat))* ((ydat - np.mean(ydat)) - beta1*(xdat - np.mean(xdat)))
    * ((ydat - np.mean(ydat)) - beta2*(xdat - np.mean(xdat))))

    term1 = a_bisect**2 / ( (beta1+beta2)**2 * (1+beta1**2) * (1+beta2**2) )
    term2 = (1+beta2**2)**2 * var_beta1
    term3 = 2 * (1+beta1**2) * (1+beta2**2) * cov_beta1beta2
    term4 = (1+beta1**2)**2 * var_beta2
    var_beta3 = term1 * ( term2 + term3 + term4 )

    #variance in the intercept 
    n = len(xdat)
    gamma1 = beta3*( (beta1+beta2)*np.sqrt( (1+beta1**2)*(1+beta2**2) ))**(-1)
    #gamma2 = beta4*(4*beta1**2 + (beta1*beta2 - 1)**2 )**(-1/2)

    term5 = ((gamma1*(1+beta2**2))/Sxx)*(xdat - np.mean(xdat)) * ((ydat - np.mean(ydat)) - beta1*(xdat - np.mean(xdat)))
    term6 = ((gamma1*(1+beta1**2))/Sxy)*(ydat - np.mean(ydat)) * ((ydat - np.mean(ydat)) - beta2*(xdat - np.mean(xdat)))
    var_b = 1/n**2 * np.sum( ((ydat-np.mean(ydat)) - beta3*(xdat-np.mean(xdat)) - n*np.mean(xdat)*(term5 + term6))**2 )

    #total error
    #error = np.sqrt(var_b + linx**2 * var_beta3 - 2*linx*np.mean(xdat)*var_beta3)
    
    residuals = ydat - func(xdat, a_bisect, b_bisect)
    sigma2 = np.sum(residuals**2) / (n - 2)
    error = np.sqrt(sigma2/n + (linx - np.mean(xdat))**2 * var_beta3)
    
    return a_bisect, b_bisect, a_bisect_err, b_bisect_err, error


def ols_bisector(func, xdat, ydat, p0xony, p0yonx, linx, liny):
    """ols bisector fit"""
    from scipy.optimize import curve_fit
    import numpy as np

    #let's recenter the x data
    xmean = np.mean(xdat)
    xdat_cent = xdat - xmean

    #using xdat as x, ydat as y
    popt1, pcov1 = curve_fit(func, xdat_cent, ydat, p0=p0xony)
    afit1, bfit1 = popt1
    aerr1, berr1 = np.sqrt(pcov1.diagonal())

    #using ydat as x, xdat as y
    popt2, pcov2 = curve_fit(func, ydat, xdat_cent, p0=p0yonx)
    ainv2, binv2 = popt2
    aerr2, berr2 = np.sqrt(pcov2.diagonal())

    afit2 = 1/ainv2    
    afit2err = np.sqrt( ( -aerr2/(ainv2**2) )**2 )
    bfit2 = -binv2/ainv2
    bfit2err = np.sqrt( (-1/ainv2 * berr2)**2 + (binv2/ainv2**2 * aerr2)**2 )

    a_bisect = (afit1 + afit2)**(-1) * (afit1*afit2 - 1 + np.sqrt( (1+ afit1**2) * (1+ afit2**2) ))
    b_bisect = np.mean(ydat) - a_bisect * np.mean(xdat)

    #variance of the slope
    Sxx = np.sum( (xdat_cent - np.mean(xdat_cent))**2 )
    Sxy = np.sum( (xdat_cent - np.mean(xdat_cent))*(ydat - np.mean(ydat)) )
    
    beta1 = afit1
    beta2 = afit2    
    beta3 = a_bisect

    var_beta1 = (1/Sxx**2) * np.sum((xdat_cent - np.mean(xdat_cent))**2 * ((ydat - np.mean(ydat)) - beta1*(xdat_cent - np.mean(xdat_cent)))**2)
    var_beta2 = (1/Sxy**2) * np.sum((ydat - np.mean(ydat))**2 * ((ydat - np.mean(ydat)) - beta2*(xdat_cent - np.mean(xdat_cent)))**2)
    
    cov_beta1beta2 = (beta1*Sxx**2)**(-1) * np.sum( (xdat_cent-np.mean(xdat_cent))*(ydat-np.mean(ydat))*(ydat-np.mean(ydat)-beta1*(xdat_cent - np.mean(xdat_cent)))*
                                                   (ydat-np.mean(ydat)-beta2*(xdat_cent-np.mean(xdat_cent))) )
    cov_beta1beta2 = (beta1/Sxx**2) * np.sum((xdat_cent - np.mean(xdat_cent)) * (ydat - np.mean(ydat))* ((ydat - np.mean(ydat)) - beta1*(xdat_cent - np.mean(xdat_cent)))
    * ((ydat - np.mean(ydat)) - beta2*(xdat_cent - np.mean(xdat_cent))))

    term1 = a_bisect**2 / ( (beta1+beta2)**2 * (1+beta1**2) * (1+beta2**2) )
    term2 = (1+beta2**2)**2 * var_beta1
    term3 = 2 * (1+beta1**2) * (1+beta2**2) * cov_beta1beta2
    term4 = (1+beta1**2)**2 * var_beta2
    var_beta3 = term1 * ( term2 + term3 + term4 )

    #variance in the intercept 
    n = len(xdat_cent)
    gamma1 = beta3*( (beta1+beta2)*np.sqrt( (1+beta1**2)*(1+beta2**2) ))**(-1)

    term5 = ((gamma1*(1+beta2**2))/Sxx)*(xdat - np.mean(xdat)) * ((ydat - np.mean(ydat)) - beta1*(xdat - np.mean(xdat)))
    term6 = ((gamma1*(1+beta1**2))/Sxy)*(ydat - np.mean(ydat)) * ((ydat - np.mean(ydat)) - beta2*(xdat - np.mean(xdat)))
    var_b = 1/n**2 * np.sum( ((ydat-np.mean(ydat)) - beta3*(xdat_cent-np.mean(xdat_cent)) - n*np.mean(xdat_cent)*(term5 + term6))**2 )

    #var_b_nocent = 1/n**2 * np.sum( ((ydat-np.mean(ydat)) - beta3*(xdat-np.mean(xdat)) - n*np.mean(xdat)*(term5 + term6))**2 )
    #total error
    error = np.sqrt(var_b + (linx-xmean)**2 * var_beta3 - 2*(linx-xmean)*np.mean(xdat_cent)*var_beta3)
    
    a_bisect_err = np.sqrt(var_beta3)
    b_bisect_err = np.sqrt(var_b + xmean**2 * var_beta3)  
    
    return a_bisect, b_bisect, a_bisect_err, b_bisect_err, error



