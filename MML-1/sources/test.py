from .vectors import add_vectors, scalar_mul_vector
from .matrices import add_matrices, matmul
from .gaussian_elimination import solve_linear_system, reduced_row_echelon_form
from .linalg_structures import rank, null_space_basis, column_space_basis


# ---------- Helper printing functions ----------

def print_matrix(name, M):
    print(f"{name} =")
    for row in M:
        print(f"    {row}")


def print_vector(name, v):
    print(f"{name} = {v}")


# ---------- Test scenarios ----------

def test_1_matrix_operations():
    print("======================================")
    print("Test 1) Matrix operations (valid case)")
    print("======================================")

    A = [[1, 2], [3, 4]]
    B = [[5, 6], [7, 8]]

    print_matrix("Matrix A", A)
    print_matrix("Matrix B", B)

    C_add = add_matrices(A, B)
    C_mul = matmul(A, B)

    print_matrix("A + B", C_add)
    print_matrix("A * B", C_mul)
    print()


def test_2_matrix_error_dimension_mismatch():
    print("======================================================")
    print("Test 2) Matrix operations (dimension mismatch -> error)")
    print("======================================================")

    A = [[1, 2, 3]]
    B = [[4, 5], [6, 7]]

    print_matrix("Matrix A", A)
    print_matrix("Matrix B", B)

    # add_matrices error
    try:
        print("Trying A + B ...")
        add_matrices(A, B)
    except ValueError as e:
        print("Received expected error in add_matrices:", e)

    # matmul error
    try:
        print("Trying A * B ...")
        matmul(A, B)  # 1x3 times 2x2 -> invalid
    except ValueError as e:
        print("Received expected error in matmul:", e)

    print()


def test_3_unique_solution():
    print("==============================================")
    print("Test 3) Linear system with UNIQUE solution")
    print("==============================================")

    # System: A x = b
    A = [[2, 1],
         [1, -1]]
    b = [5, 1]

    print_matrix("Matrix A (system)", A)
    print_vector("Vector b", b)

    result = solve_linear_system(A, b)

    print("Result type:", result["type"])
    if result["type"] == "unique":
        print_vector("Unique solution x", result["solution"])
    print()


def test_4_no_solution():
    print("============================================")
    print("Test 4) Linear system with NO solution")
    print("============================================")

    # Inconsistent system: rows are multiples but b is not
    A = [[1, 1],
         [2, 2]]
    b = [1, 3]

    print_matrix("Matrix A (system)", A)
    print_vector("Vector b", b)

    result = solve_linear_system(A, b)

    print("Result type:", result["type"])
    print("Explanation: second equation contradicts the first.")
    print()


def test_5_infinite_solutions():
    print("================================================")
    print("Test 5) Linear system with INFINITE solutions")
    print("================================================")

    # Dependent equations -> infinitely many solutions
    A = [[1, 2],
         [2, 4]]
    b = [3, 6]

    print_matrix("Matrix A (system)", A)
    print_vector("Vector b", b)

    result = solve_linear_system(A, b)

    print("Result type:", result["type"])
    if result["type"] == "infinite":
        print_vector("One particular solution x_p", result["particular_solution"])
        print("Null space basis vectors (directions of freedom):")
        for i, v in enumerate(result["null_space_basis"], start=1):
            print_vector(f"  v_{i}", v)
        print("General solution: x = x_p + t1*v1 + t2*v2 + ...")
    print()


def test_6_rank_kernel_image():
    print("===================================================")
    print("Test 6) Rank, kernel (null space) and image (column_space)")
    print("===================================================")

    A = [
        [1, -2, 3, 4],
        [-2, 4, -1, -3],
        [-1, 2, 7, 6],
    ]

    print_matrix("Matrix A", A)


    R,piv=reduced_row_echelon_form(A)
    print("Reduced_row_echelon_form:")
    for row in R:
        print(row)
    
    r = rank(A)
    ker = null_space_basis(A)
    img = column_space_basis(A)

    print(f"rank(A) = {r}")
    print("Basis for ker(A):")
    if ker:
        for i, v in enumerate(ker, start=1):
            print_vector(f"  k_{i}", v)
    else:
        print("  {0} (only the zero vector)")

    print("Basis for Im(A) (column space):")
    for i, col in enumerate(img, start=1):
        print_vector(f"  a_{i}", col)

    print()


def test_7_vector_operations():
    print("======================================")
    print("Test 7) Vector operations")
    print("======================================")

    v = [1, 2, 3]
    w = [4, 5, 6]

    print_vector("Vector v", v)
    print_vector("Vector w", w)
    print_vector("v + w", add_vectors(v, w))
    print_vector("3 * v", scalar_mul_vector(3, v))

    # Error case: size mismatch
    print("\nTrying to add vectors of different sizes:")
    try:
        add_vectors([1, 2], [1, 2, 3])
    except ValueError as e:
        print("Received expected error:", e)

    print()


# ---------- Main ----------

def main():
    test_1_matrix_operations()
    test_2_matrix_error_dimension_mismatch()
    test_3_unique_solution()
    test_4_no_solution()
    test_5_infinite_solutions()
    test_6_rank_kernel_image()
    test_7_vector_operations()


if __name__ == "__main__":
    main()
