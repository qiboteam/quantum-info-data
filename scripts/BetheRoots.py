import numpy as np
from functools import partial
from mpmath import findroot
import mpmath as mp


def f(k,delta,x):
    if delta >1:
        gamma=np.arccosh(delta)
    elif delta == 1:
        gamma=1
    else:
        gamma=np.arccos(delta)
    u=gamma*(x-1j)/2
    if delta >1:
        return np.exp(1j*k)-mp.sin(u)/mp.sin(u+1j*gamma)
    elif delta == 1:
        return np.exp(1j*k)-u/(u+1j*gamma)
    else:
        return np.exp(1j*k)-mp.sinh(u)/mp.sinh(u+1j*gamma)

def roots_YB(roots,N,delta):
    M=len(roots)
    if delta == 1:
        g=1
    elif delta > 1:
        g=np.arccosh(delta)
    else:
        g=np.arccos(delta)
    eq=[]
    for j in range(len(roots)):
        uj=g*(roots[j]-1j)/2
        if delta == 1:
            l=((uj+1j*g)/(uj))**N
        elif delta > 1:
            l=(np.sin(uj+1j*g)/np.sin(uj))**N
        else:
            l=(np.sinh(uj+1j*g)/np.sinh(uj))**N
        r=1
        for k in range(M):
            uk=g*(roots[k]-1j)/2
            if k!=j:
                if delta == 1:
                    r*=(uj-uk+1j*g)/(uj-uk-1j*g)
                elif delta > 1:
                    r*=np.sin(uj-uk+1j*g)/np.sin(uj-uk-1j*g)
                else:
                    r*=np.sinh(uj-uk+1j*g)/np.sinh(uj-uk-1j*g)
        eq.append(r-l)
    return np.real(np.sum(eq)*np.conjugate(np.sum(eq))/N**2)


def Lambda_roots(L,M,Ii,delta,reps):
    k=[]
    for j in range(len(Ii)):
        k.append(2*np.pi*Ii[j]/L)
    for n in range(reps):
        k_sol=[]
        for m in range(M):
            sum_j=0
            for j in range(M):
                Phi=0
                if m!=j:
                    Phi=1j*np.log((1+np.exp(1j*(k[m]+k[j]))-2*delta*np.exp(1j*k[m]))/(1+np.exp(1j*(k[m]+k[j]))-2*delta*np.exp(1j*k[j])))
                sum_j+=Phi
            k_sol.append(2*np.pi*Ii[m]/L-sum_j/L)
        k=k_sol
    Lambda=[]
    E=delta*L-4*delta*M
    for j in range(M):
        f1=partial(f,k[j],delta)
        Lambda.append(complex(findroot(f1,(0),tol=1000)))
        E+=4*np.cos(k[j])

    return [Lambda, k, E]

def roots_check(L,M,Ii,delta,maxreps,step):
    root_lambda=[]
    root_k = []
    c_list=[]
    energy_list=[]
    for r in range(10,maxreps,step):
        roots=Lambda_roots(L,M,Ii,delta,r)
        roots_lambda = roots[0]
        roots_k = roots[1]
        energy = roots[2]
        c=roots_YB(roots_lambda,L,delta)
        root_lambda.append(roots_lambda)
        root_k.append(roots_k)
        c_list.append(c)
        energy_list.append(energy)
    index=c_list.index(min(c_list))
    return root_lambda[index], root_k[index], c_list[index], energy_list[index]

def get_energy_gs_xxz(N, delta, maxreps=400, steps=20):
    M = N // 2
    Is = [(N//2+1)/2 + i for i in range(N//2)] #GS
    _, _, c, energy = roots_check(N, M, Is, delta, maxreps, steps)
    return energy, c

# if __name__ == "__main__":
#     import argparse
    
#     parser = argparse.ArgumentParser(description='Calculate ground state energy for XXZ model')
#     parser.add_argument('--N', type=int, default=40, help='System size (default: 40)')
#     parser.add_argument('--delta', type=float, default=0.5, help='Anisotropy parameter (default: 0.5)')
#     parser.add_argument('--maxreps', type=int, default=400, help='Maximum repetitions (default: 400)')
#     parser.add_argument('--steps', type=int, default=20, help='Step size (default: 20)')
    
#     args = parser.parse_args()
    
#     result = get_energy_gs_xxz(args.N, args.delta, args.maxreps, args.steps)
#     print(f"Ground state energy for N={args.N}, delta={args.delta}:", result[0])
#     print("Check value (should be close to 0):", result[1])