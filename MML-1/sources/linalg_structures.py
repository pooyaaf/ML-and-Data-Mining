from typing import List
from .matrices import Matrix, shape, _check_is_matrix
from .gaussian_elimination import row_echelon_form, reduced_row_echelon_form

Vector = List[float]

def rank(A: Matrix, tol=1e-12) -> int:
    _check_is_matrix(A)
    R,_=row_echelon_form(A,tol)
    r=0
    for row in R:
        if any(abs(v)>tol for v in row): r+=1
    return r

def null_space_basis(A: Matrix, tol=1e-12):
    _check_is_matrix(A)
    R,piv=reduced_row_echelon_form(A,tol)
    m,n=shape(R)
    piv=[c for c in piv if c<n]
    free=[c for c in range(n) if c not in piv]
    basis=[]
    for j in free:
        v=[0]*n; v[j]=1
        for r in range(m):
            pc=None
            for c in range(n):
                if abs(R[r][c]-1)<tol: pc=c; break
            if pc is None: continue
            coeff=R[r][j] if j<n else 0
            if abs(coeff)>tol:
                v[pc]=-coeff
        basis.append(v)
    return basis

def column_space_basis(A: Matrix, tol=1e-12):
    _check_is_matrix(A)
    R,piv=reduced_row_echelon_form(A,tol)
    m,n=shape(A)
    piv=[c for c in piv if c<n]
    return [[A[i][c] for i in range(m)] for c in piv]
