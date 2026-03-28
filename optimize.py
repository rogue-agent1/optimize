#!/usr/bin/env python3
"""Optimization: gradient descent, Newton, golden section, Nelder-Mead."""
import math
def gradient_descent(f,df,x0,lr=0.01,tol=1e-8,max_iter=10000):
    x=x0
    for _ in range(max_iter):
        g=df(x);x-=lr*g
        if abs(g)<tol: break
    return x,f(x)
def newton(f,df,ddf,x0,tol=1e-8,max_iter=100):
    x=x0
    for _ in range(max_iter):
        g=df(x);h=ddf(x)
        if abs(h)<1e-15: break
        x-=g/h
        if abs(g)<tol: break
    return x,f(x)
def golden_section(f,a,b,tol=1e-8):
    gr=(math.sqrt(5)+1)/2
    while abs(b-a)>tol:
        c=b-(b-a)/gr;d=a+(b-a)/gr
        if f(c)<f(d): b=d
        else: a=c
    return (a+b)/2,f((a+b)/2)
def nelder_mead_1d(f,x0,step=1.0,tol=1e-8,max_iter=1000):
    a,b=x0,x0+step
    if f(b)<f(a): a,b=b,a
    for _ in range(max_iter):
        if abs(b-a)<tol: break
        xr=2*a-b
        if f(xr)<f(a): b=a;a=xr
        else: b=a+(b-a)/2
    return a,f(a)
if __name__=="__main__":
    f=lambda x:(x-3)**2+1;df=lambda x:2*(x-3);ddf=lambda x:2
    x,v=gradient_descent(f,df,0.0);assert abs(x-3)<1e-4;print(f"GD: x={x:.6f}, f={v:.6f}")
    x,v=newton(f,df,ddf,0.0);assert abs(x-3)<1e-8;print(f"Newton: x={x:.6f}, f={v:.6f}")
    x,v=golden_section(f,0,10);assert abs(x-3)<1e-6;print(f"Golden: x={x:.6f}, f={v:.6f}")
    print("Optimization OK")
