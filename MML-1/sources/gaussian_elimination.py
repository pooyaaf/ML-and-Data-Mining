from typing import List, Tuple, Dict
from .matrices import Matrix, shape, _check_is_matrix

Vector = List[float]

def augment_matrix(A: Matrix, b: Vector) -> Matrix:
    _check_is_matrix(A)
    m,n = shape(A)
    if len(b)!=m:
        raise ValueError("b length mismatch")
    return [row+[bi] for row,bi in zip(A,b)]

def row_echelon_form(M: Matrix, tol=1e-12):
    _check_is_matrix(M)
    R=[row[:] for row in M]
    m,n=shape(R)
    piv=[]
    r=0
    for c in range(n):
        if r>=m: break
        pivot=None; maxv=tol
        for i in range(r,m):
            if abs(R[i][c])>maxv:
                maxv=abs(R[i][c]); pivot=i
        if pivot is None: continue
        R[r],R[pivot]=R[pivot],R[r]
        piv.append(c)
        pv=R[r][c]
        for i in range(r+1,m):
            f=R[i][c]/pv if abs(pv)>tol else 0
            for j in range(c,n):
                R[i][j]-=f*R[r][j]
        r+=1
    return R,piv

def reduced_row_echelon_form(M: Matrix, tol=1e-12):
    R,piv = row_echelon_form(M,tol)
    m,n = shape(R)
    for i,c in reversed(list(enumerate(piv))):
        pv=R[i][c]
        if abs(pv)>tol:
            R[i]=[x/pv for x in R[i]]
        for r in range(i):
            f=R[r][c]
            R[r]=[rv - f*rvp for rv,rvp in zip(R[r],R[i])]
    for i in range(m):
        for j in range(n):
            if abs(R[i][j])<tol: R[i][j]=0.0
    return R,piv

def solve_linear_system(A: Matrix, b: Vector, tol=1e-12):
    Ab=augment_matrix(A,b)
    R,piv=reduced_row_echelon_form(Ab,tol)
    m,n1=shape(R); n=n1-1

    for row in R:
        if all(abs(v)<tol for v in row[:-1]) and abs(row[-1])>tol:
            return {'type':'no_solution'}

    pivA=[c for c in piv if c<n]
    if len(pivA)==n:
        sol=[0]*n
        for r in range(m):
            pc=None
            for c in range(n):
                if abs(R[r][c]-1)<tol:
                    pc=c; break
            if pc is not None:
                sol[pc]=R[r][-1]
        return {'type':'unique','solution':sol}

    free=[c for c in range(n) if c not in pivA]
    particular=[0]*n
    for r in range(m):
        pc=None
        for c in range(n):
            if abs(R[r][c]-1)<tol: pc=c; break
        if pc is not None: particular[pc]=R[r][-1]

    ns=[]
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
        ns.append(v)

    return {'type':'infinite','particular_solution':particular,'null_space_basis':ns}
