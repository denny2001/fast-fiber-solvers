import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh

def index_profile(x, y, n0):
    """
    GRIN profile with cladding index nc. Returns nr[x,y].
    """
    delta = 0.0103
    R0 = 25.0     # µm
    nc = n0 * (1 - delta)

    X = x[:, None]
    Y = y[None, :]
    r2 = X**2 + Y**2
    r4 = X**2 * Y**2 / R0**2 / 2

    nr2 = n0**2 - 2*n0*nc*delta * (r2 + r4)/ R0**2 
    nr2 = np.clip(nr2, nc**2, None)

    return np.sqrt(nr2)

def solve_modes(wavelength, n0, x, y, nr, num_modes=6):
    """
    Solve (T + V) ψ = β ψ using an iterative eigensolver.
    T is applied via FFTs; V is a pointwise potential.
    """
    # constants and grids
    k0 = 2*np.pi / wavelength
    dx = x[1] - x[0]
    dy = y[1] - y[0]
    Nx, Ny = len(x), len(y)
    N = Nx * Ny

    # potential term
    V = (k0 / (2*n0)) * (n0**2 - nr**2)

    # kinetic term in k-space
    kx = np.fft.fftfreq(Nx, d=dx) * 2*np.pi
    ky = np.fft.fftfreq(Ny, d=dy) * 2*np.pi
    kx, ky = np.meshgrid(kx, ky, indexing='ij')
    T_k = (kx**2 + ky**2) / (2 * n0 * k0)

    # define matvec for H_operator
    def matvec(psi_flat):
        psi = psi_flat.reshape(Nx, Ny)
        psi_k = np.fft.fft2(psi)
        Tpsi = np.fft.ifft2(T_k * psi_k)
        Hpsi = Tpsi + V * psi
        return Hpsi.ravel()

    H_op = LinearOperator((N, N), matvec=matvec, dtype=np.complex128)

    # compute the first num_modes eigenpairs (smallest magnitude β)
    eigvals, eigvecs = eigsh(H_op, k=num_modes, which='SA')
    eigenmodes = eigvecs.T.reshape(num_modes, Nx, Ny)
    return eigvals, eigenmodes

if __name__ == '__main__':
    # grid parameters
    xy_res = 512
    L = 300.0
    x = np.linspace(-L/2, L/2, xy_res)
    y = np.linspace(-L/2, L/2, xy_res)

    # physical constants
    wavelength = 1.064
    n0 = 1.472

    num_modes = 200
    nr = index_profile(x, y, n0)

    # Solve
    eigenvalues, eigenmodes = solve_modes(wavelength, n0, x, y, nr, num_modes)

    np.save(f'eigenvalues1064_{num_modes}_res{xy_res}.npy', eigenvalues)
    np.save(f'eigenmodes1064_{num_modes}_res{xy_res}.npy', eigenmodes)
