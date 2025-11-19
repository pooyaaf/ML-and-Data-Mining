from typing import List, Tuple
Matrix = List[List[float]]

def shape(A: Matrix) -> Tuple[int,int]:
    if len(A)==0:
        return (0,0)
    return (len(A), len(A[0]))

def _check_is_matrix(A: Matrix) -> None:
    if not A: return
    r = len(A[0])
    for i,row in enumerate(A):
        if len(row)!=r:
            raise ValueError(f"Row {i} length mismatch")

def add_matrices(A: Matrix, B: Matrix) -> Matrix:
    _check_is_matrix(A); _check_is_matrix(B)
    mA,nA = shape(A); mB,nB = shape(B)
    if (mA,nA)!=(mB,nB):
        raise ValueError("Matrix size mismatch")
    return [[a+b for a,b in zip(rA,rB)] for rA,rB in zip(A,B)]

def matmul(A: Matrix, B: Matrix) -> Matrix:
    _check_is_matrix(A); _check_is_matrix(B)
    m,nA=shape(A); nB,k=shape(B)
    if nA!=nB:
        raise ValueError("Inner dimensions mismatch")
    BT=list(map(list, zip(*B)))
    C=[]
    for i in range(m):
        row=[]
        for j in range(k):
            row.append(sum(A[i][p]*BT[j][p] for p in range(nA)))
        C.append(row)
    return C
