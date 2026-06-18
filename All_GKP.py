#!/usr/bin/env python
# coding: utf-8
# %%
import numpy as np
from math import ceil
import sys

def psi_fast(xs_in: np.ndarray, tq: float, tp: float, Delta: float, trunc: int, Parameters_aux):
    """
    Calculates the GKP wavefunction using Log-Sum-Exp stability.
    Psi = Sum_m ( Gaussian(m) * Theta(m) )
        = Sum_m Sum_k ( Gaussian(m) * q^(k^2) * exp(2ijk z_m) )
    We compute the exponents of all (m, k) terms, shift them to avoid overflow,
    sum them, and then re-exponentiate.
    """
    x = np.array(xs_in, dtype=np.complex128)
    
    # --- 1. Constants ---
    Delta2 = Parameters_aux[0]
    Delta4 = Parameters_aux[1]
    Delta6 = Parameters_aux[2]
    Delta8 = Parameters_aux[3]
    
    # Denominators and Prefactors
    denom = Parameters_aux[4]
    pref = Parameters_aux[5]
    norm_factor = Parameters_aux[6]
    
    # Theta parameter q (log form)
    # q1 = exp(log_q)
    log_q = Parameters_aux[7]

    ln_q_real = Parameters_aux[8]
    
    # Machine epsilon for float64 is approx 2.2e-16. ln(eps) ~ -36.
    # We use -37 to be safe.
    log_eps = Parameters_aux[9]
    
    # Avoid division by zero if q is exactly 1 (unlikely here)
    k_trunc = Parameters_aux[10]
    
    
    # --- 2. Grid Setup ---
    # m range: External sum
    m_vals = Parameters_aux[11]
    l_vals = Parameters_aux[12]
    
    # k range: Theta function sum (internal)
    # We use k to distinguish from m. Theta sums k from -infinity to infinity.
    # Convergence is fast, k_trunc=10 is usually safe.
    k_vals = Parameters_aux[13]
    
    # x grid
    x_grid = x.reshape(1, 1, 1, -1) # Shape: (1, 1, 1, N)

    # --- 3. Calculate "Gaussian(m)" Exponent ---
    # This is -num/denom from the original code
    
    # Terms independent of m and of l
    term_x2 = 2*(tq**2 + tq*x_grid + x_grid**2)
    term_delta2 = 2j*tp*(tq - x_grid) * Delta2
    term_delta4 = (tp**2 + tq**2 + x_grid**2) * Delta4
    
    # Terms dependent on m and l (broadcasting m_vals and l_vals against x_grid)
    term_l_quad    = Parameters_aux[14]
    term_m_quad    = Parameters_aux[15]
    term_lm_linear = 4 * l_vals * np.sqrt(np.pi) * (2*m_vals*np.sqrt(np.pi) + x_grid - 1j*tp*Delta2 + tq*(2 + Delta4))
    term_m_linear  = 4 * m_vals * np.sqrt(np.pi) * (tq + 1j*tp*Delta2 + x_grid*(2 + Delta4))
    
    num = (term_x2 - term_delta2 + term_delta4 + term_l_quad + term_m_quad - term_lm_linear + term_m_linear)
    
    # The exponent from the 'Gaussian' part
    log_gaussian = -num / denom
    
    # --- 4. Calculate "Theta(m)" Exponent ---
    # theta_term_k = q^(k^2) * exp(2i * k * z1)
    # log_theta_term_k = k^2 * log_q + 2i * k * z1
    
    # Calculate z1 (depends on m, l, and x)
    z1_num = -1j * np.sqrt(np.pi) * (2*(l_vals + m_vals)*np.sqrt(np.pi) - tq + x_grid - 1j*tp*Delta2)
    z1 = z1_num / denom
    
    # The exponent from the 'Theta' part
    # k_vals is (1, 1, K, 1), z1 is (M, L, 1, N) -> broadcasts to (M, L, K, N)
    log_theta = (k_vals**2) * log_q + 2j * k_vals * z1

    # --- 5. Log-Sum-Exp ---
    # Total exponent matrix: shape (M, L, K, N)
    total_log_terms = log_gaussian + log_theta
    
    # Find max real part for stability (per x point)
    # We want to sum over axes 0 (m), 1 (l), and 2 (k)
    max_log = np.max(np.real(total_log_terms), axis=(0, 1, 2), keepdims=True)
    
    # Subtract max, exponentiate, sum, then multiply by exp(max)
    # sum_mk exp(E_mk - E_max)
    sum_terms = np.sum(np.exp(total_log_terms - max_log), axis=(0, 1, 2))
    
    # Reconstruct result
    # We separate the phase of max_log? No, max_log is Real (derived from np.abs or np.real).
    # Actually, to be precise: shift by max(Re(log)).
    
    final_val = (pref / norm_factor) * np.exp(max_log.reshape(-1)) * sum_terms
    
    return final_val

def maxFidToH(vec):
    # idea is we can just add up the two maximum elements of the list |u|, |v|, |w\, then multiply by 1/sqrt(2).
    # This is equivalent to calculating the sum of |u|+|v|+|w| and then taking away the minimum of |u|,|v|,|w|

    abs_vec=np.abs(vec)
    #print(vec)
    return ((np.sum(np.abs(vec))-np.min(abs_vec))/np.sqrt(2) + 1)/2
def bloch_vector(rho00,rho01,rho11):
    # calculate bloch vector from above:
    #         bVector[tq_, tp_, \[CapitalDelta]_] :=
    #  Module[{norm, rx, ry, rz},
    #   norm = \[Rho]ll [tq, tp, \[CapitalDelta], 0] + \[Rho]ll [tq,
    #      tp, \[CapitalDelta], 1];
    #   rx = 2*Re[\[Rho]01 [tq, tp, \[CapitalDelta]]]/norm;
    #   ry = -2*Im[\[Rho]01 [tq, tp, \[CapitalDelta]]]/norm;
    #   rz = 2*\[Rho]ll [tq, tp, \[CapitalDelta], 0]/norm - 1; {rx, ry, rz}]
    norm = rho00 + rho11
    rx = 2 * np.real(rho01) / norm
    ry = -2 * np.imag(rho01) / norm
    rz = 2 * rho00 / norm - 1
    return np.array([rx, ry, rz])

def calcMaxFid(tq,tp,delta):
    
    
    num_K = np.ceil(5/delta/np.sqrt(np.pi)) #at 5 works well, no difference after that
    #print(num_K)
    
    #Defining the resolution of the numerical calculation of wavefunction
    if (delta > 0.3):
        M = 2000
    elif (delta > 0.2):
        M = 1000
    elif (delta > 0.15):
        M = 800
    else:
        M = 300
    
#     M = 40
    dx=np.sqrt(np.pi)/(2*M+1)
    xs = np.arange(-np.sqrt(np.pi)* int(30/delta), np.sqrt(np.pi)* int(30/delta)+dx,dx)
    
    #Defining a set of parameters outside of the wavefunction calculation saves some computation time
    Parameters_aux = []
    
    trunc = int(num_K)
    Delta = delta
    
    # --- 1. Constants ---
    Delta2 = Delta**2
    Delta4 = Delta**4
    Delta6 = Delta**6
    Delta8 = Delta**8
    
    Parameters_aux.append(Delta2) #[0]
    Parameters_aux.append(Delta4)
    Parameters_aux.append(Delta6)
    Parameters_aux.append(Delta8) #[3]
    
    # Denominators and Prefactors
    denom = 2 * Delta2 * (3 + Delta4)
    pref = np.sqrt(2) * np.pi * Delta
    norm_factor = np.sqrt(3 + Delta4)
    
    Parameters_aux.append(denom) #[4]
    Parameters_aux.append(pref)
    Parameters_aux.append(norm_factor) #[6]
    
    # Theta parameter q (log form)
    # q1 = exp(log_q)
    log_q = -np.pi * (2 + Delta4) / denom

    ln_q_real = np.real(log_q)
    
    Parameters_aux.append(log_q) #[7]
    Parameters_aux.append(ln_q_real) #[8]
    
    # Machine epsilon for float64 is approx 2.2e-16. ln(eps) ~ -36.
    # We use -37 to be safe.
    log_eps = -37.0
    Parameters_aux.append(log_eps) #[9]
    
    # Avoid division by zero if q is exactly 1 (unlikely here)
    if ln_q_real > -1e-12:
        # If q is very close to 1, the series converges slowly. 
        # We cap it to avoid massive computation.
        k_trunc = 160
        Parameters_aux.append(k_trunc) #[10]
    else:
        # Solve K > sqrt(log_eps / ln_q)
        val = log_eps / ln_q_real
        # Add +2 buffer to be safe against the oscillatory phase part
        k_trunc = int(np.ceil(np.sqrt(val))) + 2
        Parameters_aux.append(k_trunc) #[10]
    
    
    # --- 2. Grid Setup ---
    # m range: External sum
    m_vals = np.arange(-trunc, trunc + 1).reshape(-1, 1, 1, 1) # Shape: (M, 1, 1, 1)
    l_vals = np.arange(-trunc, trunc + 1).reshape(1, -1, 1, 1) # Shape: (1, L, 1, 1)
    
    # k range: Theta function sum (internal)
    # We use k to distinguish from m. Theta sums k from -infinity to infinity.
    # Convergence is fast, k_trunc=10 is usually safe.
    k_vals = np.arange(-k_trunc, k_trunc + 1).reshape(1, 1, -1, 1) # Shape: (1, 1, K, 1)
    
    Parameters_aux.append(m_vals) #[11]
    Parameters_aux.append(l_vals) #[12]
    Parameters_aux.append(k_vals) #[13]
    
    # Terms dependent on m and l (broadcasting m_vals and l_vals against x_grid)
    term_l_quad    = 4 * (l_vals**2) * np.pi * (2 + 4*Delta4 + Delta8)
    term_m_quad    = 4 * (m_vals**2) * np.pi * (2 + 4*Delta4 + Delta8)
    
    Parameters_aux.append(term_l_quad) #[14]
    Parameters_aux.append(term_m_quad) #[15]
    
    
    wf = np.zeros(len(xs), dtype = np.complex128) #initialize wavefunction variable
    
    for idx, x in enumerate(xs): #fill the wave function
    	
    	val_add = psi_fast(x,tq,tp,delta,int(num_K),Parameters_aux)
    	wf[idx] = val_add[0]
    
    #for effective squeezing in p: integration factors are out of phase
    
    Norma = np.complex128(np.trapz((np.abs(wf))**2, xs)) #normalization needed for this part of the code
        
    wf = wf/np.sqrt(Norma)
    
    xs_extra = np.arange(np.sqrt(np.pi)* int(30/delta)+dx, np.sqrt(np.pi)* int(30/delta)+dx + 2*np.sqrt(np.pi),dx)
    wf_extra = psi_fast(xs_extra,tq,tp,delta,int(num_K),Parameters_aux)
    
    wf_extra = wf_extra/np.sqrt(Norma)
    
    wf_extend = np.concatenate((wf,wf_extra))
    
    Tr_p = np.complex128(np.trapz(wf * np.conj(wf_extend[len(wf_extra):]), xs))
    
    Delta_p = np.sqrt(-1 * np.log((np.abs(Tr_p))**2) / (2*np.pi))
    
    ###
    
    #for effective squeezing in q: integration factors are in phase, but there is an extra factor
    
    exp_fac = np.exp(2j * np.sqrt(np.pi) * xs)
    
    Tr_q = np.complex128(np.trapz(exp_fac * (np.abs(wf))**2, xs))
    
    Delta_q = np.sqrt(-1 * np.log((np.abs(Tr_q))**2) / (2*np.pi))
    
    ###

    # calculate rholl
    def rholl_summand_integrand(l,K):
        offset = (2*K+l)*np.sqrt(np.pi)
        mask = (xs >= offset-np.sqrt(np.pi)/2) & (xs <=  offset+np.sqrt(np.pi)/2) #choose the x and wavefunct values to integrate over from the original list
        wf_prime = np.zeros_like(xs,np.complex128)
        wf_prime[mask] = wf[mask] # values of x that should be integrated over
        return wf_prime
    def rholl(l): #executing the stabilizer SSD truncated sum and numerical integration
        Ks=np.arange(-num_K,num_K+1)
        rho_integrand =  np.zeros_like(xs,np.complex128)
        for K in Ks:
            rho_integrand += rholl_summand_integrand(l,K)
        return np.trapz(np.abs(rho_integrand)**2,xs)

    rho00 = rholl(0)
    rho11 = rholl(1)

    # calculate rho01:

    Ks=np.arange(-num_K,num_K+1)
    Ls=np.arange(-num_K,num_K+1)
    rho_integrand = np.zeros_like(xs[(xs >= -np.sqrt(np.pi)/2) & (xs <= np.sqrt(np.pi)/2)], np.complex128)
    
    for K in Ks: # assume these are K->n and L->n'
        for L in Ls:
            
            offsetA = 2*(K + L)*np.sqrt(np.pi)
            
            offsetB = (2*L + 1)*np.sqrt(np.pi)
            
            wfA = wf[(xs >= offsetA-np.sqrt(np.pi)/2) & (xs <=  offsetA+np.sqrt(np.pi)/2)] # values of x that should be integrated over
            
            wfB = wf[(xs >= offsetB-np.sqrt(np.pi)/2) & (xs <=  offsetB+np.sqrt(np.pi)/2)] # values of x that should be integrated over
            
            
            if (len(wfA) > 0) & (len(wfB) > 0):
                rho_integrand += np.asarray((-1)**K * 2/(1-2*K)*wfA*np.conj(wfB),np.complex128) # element-wise multiplication
    
    rho01 = np.trapz(rho_integrand,xs[(xs >= -np.sqrt(np.pi)/2) & (xs <= np.sqrt(np.pi)/2)]) / np.pi
    
    bloch_vec = bloch_vector(rho00,rho01,rho11)

    return maxFidToH(bloch_vec), Delta_p, Delta_q

# %%
num_code = float(sys.argv[1]) #number determines which delta value is used and which slice of the plot is calculated

delta = ((num_code-1)//25 +1)/10

slng = int((num_code - 1)%25) #slicing of the plot

tq_vals = np.linspace(0, np.sqrt(np.pi), 100)
tp_vals = np.linspace(0, np.sqrt(np.pi), 100)

tp_vals_slc = tp_vals[4*slng:4*(slng+1)] #slice
    
fids = []
Deltas_p = []
Deltas_q = []

for tp in tp_vals_slc:
    
    fids_row = []
    Deltas_p_row = []
    Deltas_q_row = []
    
    for tq in tq_vals:
        
        fid_val, delta_p_val, delta_q_val = calcMaxFid(tq,tp,delta)
        
        fids_row.append(fid_val)
        Deltas_p_row.append(delta_p_val)
        Deltas_q_row.append(delta_q_val)
        

    fids.append(fids_row)
    Deltas_p.append(Deltas_p_row)
    Deltas_q.append(Deltas_q_row)
    
fids = np.array(fids, dtype=np.float64)
Deltas_p = np.array(Deltas_p, dtype=np.float64)
Deltas_q = np.array(Deltas_q, dtype=np.float64)

for i in fids:
    for j in i:
        print(j)

print('Squeezing in p')

for i in Deltas_p:
    for j in i:
        print(j)

print('Squeezing in q')

for i in Deltas_q:
    for j in i:
        print(j)
