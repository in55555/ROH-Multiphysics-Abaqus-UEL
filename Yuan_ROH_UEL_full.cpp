// Public-model reproduction: Yuan, Aitharaju and Fish (2020).
// DOI: 10.1002/nme.6274. Section 4.1.1.
// Approximate reproduction: independently computed reference RVE, assumed
// thermal/plasticity/fracture parameters and viscous damage regularization.
// Fully coupled Abaqus Newton solution instead of the original staggered solver.
//
// Units: N, mm, MPa, s, deg C.
// Engineering strain ordering: 11, 22, 33, 12, 13, 23.

#include <vector>
#include <cmath>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <limits>
#include <atomic>
#include <memory>
#include <cppad/cppad.hpp>
#include <cppad/utility/thread_alloc.hpp>

#include <omi_for_c.h>
#include <SMAAspUserSubroutines.h>

// Ordinary vectors and matrices, indexed from zero.
typedef std::vector<double> Vector;
typedef std::vector<Vector> Matrix;

const int NNODE = 20;
const int NDOF = 4;
const int NDOFEL = NNODE * NDOF;
const int NINPT = 27;
const int NSVINT = 54;
const int NMICRO = 12;
const int NINPUT = 20;
const int NSVARS = NINPT * NSVINT;
const int NPROPS = 17;
const int NSDV = 43;
const double PI = 3.141592653589793;
const double damage_limit = 0.9999;

// Reference RVE: periodic square cross-section, circular continuous fiber,
// 84 x 84 bilinear elements; Vf = 0.50 (Yuan Fig. 1).
// E and P: phase strain/gradient responses to independent unit load cases.
// L_c, A_f, A_m: integrated reference RVE stress responses.
// D_c, A_tf, A_tm: integrated reference RVE responses for minus heat flux.
// All coefficients below were computed by linear periodic RVE FEM.
// C_f and C_m: MPa. Thermal tensors: W/(m K), numerically N/(s K).
const double fiber_fraction = 0.5;
const Matrix C_f = {
    {190023.33619918, 466.72398364711, 466.72398364711, 0, 0, 0},
    {466.72398364711, 14934.479672942, 3734.4796729423, 0, 0, 0},
    {466.72398364711, 3734.4796729423, 14934.479672942, 0, 0, 0},
    {0, 0, 0, 19500, 0, 0},
    {0, 0, 0, 0, 19500, 0},
    {0, 0, 0, 0, 0, 5600}};
const Matrix C_m = {
    {6897.8102189781, 4051.0948905109, 4051.0948905109, 0, 0, 0},
    {4051.0948905109, 6897.8102189781, 4051.0948905109, 0, 0, 0},
    {4051.0948905109, 4051.0948905109, 6897.8102189781, 0, 0, 0},
    {0, 0, 0, 1423.3576642336, 0, 0},
    {0, 0, 0, 0, 1423.3576642336, 0},
    {0, 0, 0, 0, 0, 1423.3576642336}};
const Matrix E_f = {
    {1, 0, 0, 0, 0, 0},
    {0.10005121402139, 0.73093898996836, 0.053569695451652, 0, 0, 0},
    {0.10005121402138, 0.053569695451651, 0.73093898996838, 0, 0, 0},
    {0, 0, 0, 0.24908930044818, 0, 0},
    {0, 0, 0, 0, 0.24908930044818, 0},
    {0, 0, 0, 0, 0, 0.4478726718584}};
const Matrix E_m = {
    {1, 0, 0, 0, 0, 0},
    {-0.10005121402139, 1.2690610100316, -0.053569695451652, 0, 0, 0},
    {-0.10005121402138, -0.053569695451651, 1.2690610100316, 0, 0, 0},
    {0, 0, 0, 1.7509106995518, 0, 0},
    {0, 0, 0, 0, 1.7509106995518, 0},
    {0, 0, 0, 0, 0, 1.5521273281416}};
const Matrix P_ff = {
    {0, 0, 0, 0, 0, 0},
    {0.013027753653332, 0.47684507415611, 0.044265071977184, 0, 0, 0},
    {0.013027753653331, 0.044265071977177, 0.47684507415608, 0, 0, 0},
    {0, 0, 0, 0.81003752628819, 0, 0},
    {0, 0, 0, 0, 0.81003752628818, 0},
    {0, 0, 0, 0, 0, 0.74028676363201}};
const Matrix P_fm = {
    {0, 0, 0, 0, 0, 0},
    {-0.11307896767472, -0.20778406412447, -0.097834767428836, 0, 0, 0},
    {-0.11307896767472, -0.097834767428828, -0.20778406412446, 0, 0, 0},
    {0, 0, 0, -0.059126826736364, 0, 0},
    {0, 0, 0, 0, -0.059126826736364, 0},
    {0, 0, 0, 0, 0, -0.18815943549041}};
const Matrix P_mf = {
    {0, 0, 0, 0, 0, 0},
    {-0.013027753653332, -0.47684507415611, -0.044265071977184, 0, 0, 0},
    {-0.013027753653331, -0.044265071977177, -0.47684507415608, 0, 0, 0},
    {0, 0, 0, -0.81003752628819, 0, 0},
    {0, 0, 0, 0, -0.81003752628818, 0},
    {0, 0, 0, 0, 0, -0.74028676363201}};
const Matrix P_mm = {
    {0, 0, 0, 0, 0, 0},
    {0.11307896767472, 0.20778406412447, 0.097834767428836, 0, 0, 0},
    {0.11307896767472, 0.097834767428828, 0.20778406412446, 0, 0, 0},
    {0, 0, 0, 0.059126826736364, 0, 0},
    {0, 0, 0, 0, 0.059126826736364, 0},
    {0, 0, 0, 0, 0, 0.18815943549041}};
const Matrix L_c = {
    {98101.952548336, 2645.1098364102, 2645.1098364102, 0, 0, 0},
    {2645.10983641, 9826.4872552829, 4150.642654389, 0, 0, -1.0122467371688e-12},
    {2645.10983641, 4150.642654389, 9826.487255283, 0, 0, 0},
    {0, 0, 0, 3674.7067611675, -2.2254460915142e-12, 0},
    {0, 0, 0, 0, 3674.7067611676, 0},
    {0, -2.1419858955659e-12, 1.7812098570733e-12, 0, 0, 2358.6596453919}};
const Matrix A_f = {
    {-95058.364400766, -1167.2880153594, -1167.2880153594, 0, 0, 0},
    {-183.07450943251, -5558.1242132966, -1764.8561640031, 0, 0, 1.2941634864997e-12},
    {-183.07450943251, -1764.8561640031, -5558.1242132968, 0, 0, 0},
    {0, 0, 0, -2428.6206793697, 2.6193347621092e-12, 0},
    {0, 0, 0, 1.6513956272324e-12, -2428.6206793698, 0},
    {0, 3.1152310955461e-12, -2.1497670180462e-12, 0, 0, -1254.0434812035}};
const Matrix A_m = {
    {-3043.5881475776, -1477.8218210508, -1477.8218210508, 0, 0, 0},
    {-2462.0353269776, -4268.3630419863, -2385.7864903859, 0, 0, 0},
    {-2462.0353269776, -2385.7864903859, -4268.3630419862, 0, 0, 0},
    {0, 0, 0, -1246.0860817978, 0, 0},
    {0, 0, 0, 0, -1246.0860817978, 0},
    {0, 0, 0, 0, 0, -1104.6161641884}};
// Reference fiber conductivity: diag(7, 1.4, 1.4).
const Matrix K_f = {
    {7.0, 0.0, 0.0},
    {0.0, 1.4, 0.0},
    {0.0, 0.0, 1.4}};
const Matrix K_m = {
    {0.24, 0, 0},
    {0, 0.24, 0},
    {0, 0, 0.24}};
const Matrix E_tf = {
    {1, 0, 0},
    {0, 0.46331467549807, 0},
    {0, 0, 0.46331467549807}};
const Matrix E_tm = {
    {1, 0, 0},
    {0, 1.5366853245019, 0},
    {0, 0, 1.5366853245019}};
const Matrix P_tff = {
    {0, 0, 0},
    {0, 0.64772366750233, 0},
    {0, 0, 0.64772366750233}};
const Matrix P_tfm = {
    {0, 0, 0},
    {0, -0.1110383430004, 0},
    {0, 0, -0.1110383430004}};
const Matrix P_tmf = {
    {0, 0, 0},
    {0, -0.64772366750233, 0},
    {0, 0, -0.64772366750233}};
const Matrix P_tmm = {
    {0, 0, 0},
    {0, 0.1110383430004, 0},
    {0, 0, 0.1110383430004}};
const Matrix D_c = {
    {3.62, 0, 0},
    {0, 0.50872251178888, 0},
    {0, 0, 0.50872251178888}};
const Matrix A_tf = {
    {-3.5000000000003, 0, 0},
    {0, -0.32432027284865, 0},
    {0, 0, -0.32432027284865}};
const Matrix A_tm = {
    {-0.12000000000001, 0, 0},
    {0, -0.18440223894023, 0},
    {0, 0, -0.18440223894023}};

const double matrix_fraction = 1.0 - fiber_fraction;

// -------- CppAD thread management --------
// Each Abaqus worker owns its own tape and CppAD memory pool.
// UEXTERNALDB initializes the allocator before any element calculations.

typedef CppAD::AD<double> ADdouble;
typedef std::vector<ADdouble> ADVector;

static std::atomic<bool> cppad_initialized(false);
static std::atomic<bool> cppad_parallel_mode(false);
static std::size_t cppad_num_threads = 1;
static thread_local std::size_t cppad_worker_id = 0;

struct WorkerTapes
{
    CppAD::ADFun<double> material;
    CppAD::ADFun<double> cure;
    bool material_ready = false;
    bool cure_ready = false;
};

static std::vector<std::unique_ptr<WorkerTapes>> cppad_tapes;

bool cppad_in_parallel()
{
    return cppad_parallel_mode.load(std::memory_order_acquire);
}

std::size_t cppad_thread_num()
{
    return cppad_worker_id;
}

void cppad_error(const char *message)
{
    std::fprintf(stderr, "[CppAD] %s\n", message);
    std::abort();
}

void initializeCppad(int nthreads)
{
    if (cppad_initialized.load(std::memory_order_acquire))
        return;
    if (nthreads < 1 || nthreads > CPPAD_MAX_NUM_THREADS)
        cppad_error("Invalid Abaqus thread count or CPPAD_MAX_NUM_THREADS exceeded.");

    cppad_worker_id = 0;
    cppad_num_threads = nthreads;
    cppad_parallel_mode.store(false, std::memory_order_release);
    cppad_tapes.resize(nthreads);
    CppAD::thread_alloc::parallel_setup(cppad_num_threads,
                                        cppad_in_parallel, cppad_thread_num);
    CppAD::parallel_ad<double>();
    CppAD::thread_alloc::hold_memory(true);
    cppad_parallel_mode.store(nthreads > 1, std::memory_order_release);
    cppad_initialized.store(true, std::memory_order_release);
    std::printf("[CppAD] Initialized: %d threads (maximum %d).\n",
                nthreads, CPPAD_MAX_NUM_THREADS);
}

void bindCppadThread(int tid)
{
    if (!cppad_initialized.load(std::memory_order_acquire))
        cppad_error("CppAD was not initialized by UEXTERNALDB.");
    if (tid < 0 || (std::size_t)tid >= cppad_num_threads)
        cppad_error("Abaqus thread ID out of range.");
    cppad_worker_id = (std::size_t)tid;
}

WorkerTapes &workerTapes()
{
    if (!cppad_initialized.load(std::memory_order_acquire))
        cppad_error("CppAD not initialized.");
    // Each thread accesses a different vector entry. Never resize in a UEL.
    if (!cppad_tapes[cppad_worker_id])
        cppad_tapes[cppad_worker_id].reset(new WorkerTapes());
    return *cppad_tapes[cppad_worker_id];
}

void releaseCppad()
{
    if (!cppad_initialized.load(std::memory_order_acquire))
        return;
    // All worker calls must have finished before this function is executed.
    cppad_parallel_mode.store(false, std::memory_order_release);
    cppad_worker_id = 0;
    cppad_tapes.clear();
    CppAD::thread_alloc::parallel_setup(1, nullptr, nullptr);
    CppAD::parallel_ad<double>();
    CppAD::thread_alloc::hold_memory(false);
    for (std::size_t tid = 0; tid < cppad_num_threads; ++tid)
        CppAD::thread_alloc::free_available(tid);
    cppad_num_threads = 1;
    cppad_initialized.store(false, std::memory_order_release);
    std::printf("[CppAD] Parallel resources released.\n");
}

extern "C" void FOR_NAME(uexternaldb, UEXTERNALDB)(int *LOP, int *LRESTART,
                                                   double *TIME, double *DTIME, int *KSTEP, int *KINC)
{
    if (*LOP == 0 || *LOP == 4)
    {
        initializeCppad(GETNUMTHREADS());
    }
    else if (*LOP == 3)
        releaseCppad();
}

// -------- Basic numerical functions --------

Matrix zeroMatrix(int rows, int cols)
{
    return Matrix(rows, Vector(cols, 0.0));
}

double dot(const Vector &a, const Vector &b)
{
    double result = 0.0;
    for (int i = 0; i < (int)a.size(); ++i)
        result += a[i] * b[i];
    return result;
}

Vector multiply(const Matrix &A, const Vector &x)
{
    Vector y(A.size(), 0.0);
    for (int i = 0; i < (int)A.size(); ++i)
        for (int j = 0; j < (int)x.size(); ++j)
            y[i] += A[i][j] * x[j];
    return y;
}

ADVector multiplyAD(const Matrix &A, const ADVector &x)
{
    ADVector y(A.size(), 0.0);
    for (int i = 0; i < (int)A.size(); ++i)
        for (int j = 0; j < (int)x.size(); ++j)
            y[i] += A[i][j] * x[j];
    return y;
}

double maxNorm(const Vector &x)
{
    double result = 0.0;
    for (int i = 0; i < (int)x.size(); ++i)
    {
        if (!std::isfinite(x[i]))
            return std::numeric_limits<double>::infinity();
        result = std::max(result, std::abs(x[i]));
    }
    return result;
}

// Gaussian elimination with partial pivoting. A and b are local copies.
bool solveLinearSystem(Matrix A, Vector b, Vector &x)
{
    int n = (int)b.size();
    x.assign(n, 0.0);
    double scale = 0.0;
    for (int i = 0; i < n; ++i)
        scale = std::max(scale, maxNorm(A[i]));
    if (!std::isfinite(scale) || scale <= 0.0)
        return false;

    for (int k = 0; k < n; ++k)
    {
        int pivot = k;
        for (int i = k + 1; i < n; ++i)
            if (std::abs(A[i][k]) > std::abs(A[pivot][k]))
                pivot = i;
        if (std::abs(A[pivot][k]) < 1.e-13 * scale)
            return false;
        std::swap(A[k], A[pivot]);
        std::swap(b[k], b[pivot]);

        for (int i = k + 1; i < n; ++i)
        {
            double factor = A[i][k] / A[k][k];
            A[i][k] = 0.0;
            for (int j = k + 1; j < n; ++j)
                A[i][j] -= factor * A[k][j];
            b[i] -= factor * b[k];
        }
    }
    for (int i = n - 1; i >= 0; --i)
    {
        double value = b[i];
        for (int j = i + 1; j < n; ++j)
            value -= A[i][j] * x[j];
        x[i] = value / A[i][i];
    }
    return std::isfinite(maxNorm(x));
}

struct Material
{
    double angle, Tref, c0;
    double rho_f, rho_m, cp_f, cp_m, heat;
    double yield, hardening, compression, Gf, Gm, rk_dt, k_air;
    double eta_f, eta_m;
};

bool readMaterial(const double *PROPS, Material &p, int nprops = NPROPS)
{
    if (nprops != NPROPS)
        return false;
    p.angle = PROPS[0];
    p.Tref = PROPS[1];
    p.c0 = PROPS[2];
    p.rho_f = PROPS[3];
    p.rho_m = PROPS[4];
    p.cp_f = PROPS[5];
    p.cp_m = PROPS[6];
    p.heat = PROPS[7];
    p.yield = PROPS[8];
    p.hardening = PROPS[9];
    p.compression = PROPS[10];
    p.Gf = PROPS[11];
    p.Gm = PROPS[12];
    p.rk_dt = PROPS[13];
    p.k_air = PROPS[14];
    p.eta_f = PROPS[15];
    p.eta_m = PROPS[16];

    for (int i = 0; i < nprops; ++i)
        if (!std::isfinite(PROPS[i]))
            return false;
    return p.Tref > -273.15 && p.c0 >= 0.0 && p.c0 <= 1.0 && p.rho_f > 0.0 && p.rho_m > 0.0 && p.cp_f > 0.0 && p.cp_m > 0.0 && p.heat >= 0.0 && p.yield > 0.0 && p.hardening >= 0.0 && p.compression > 0.0 && p.Gf > 0.0 && p.Gm > 0.0 && p.rk_dt > 0.0 && p.k_air > 0.0 && p.k_air <= K_m[0][0] && p.eta_f >= 0.0 && p.eta_m >= 0.0;
}

struct History
{
    double c, kf, km, eqp, df, dm;
    Vector ep, em, mu;
    bool initialized;
    History() : c(0.0), kf(0.0), km(0.0), eqp(0.0), df(0.0), dm(0.0),
                ep(6, 0.0), em(6, 0.0), mu(NMICRO, 0.0), initialized(false) {}
};

History readState(const double *s, const Material &p)
{
    History h;
    h.initialized = s[41] > 0.5;
    h.c = h.initialized ? s[0] : p.c0;
    h.kf = s[1];
    h.km = s[2];
    h.eqp = s[3];
    h.df = h.initialized ? s[34] : 0.0;
    h.dm = h.initialized ? s[35] : 0.0;
    for (int i = 0; i < 6; ++i)
    {
        h.ep[i] = s[4 + i];
        h.em[i] = s[10 + i];
        h.mu[i] = s[42 + i];
        h.mu[6 + i] = s[48 + i];
    }
    return h;
}

// -------- Cure kinetics: classical RK4, no additional nodal DOF --------

// A noninteger power at zero has a zero first derivative here.
// The positive argument prevents log(0) inside CppAD's power operation.
ADdouble positivePower(const ADdouble &x, double power)
{
    ADdouble safe = CppAD::CondExpGt(x, ADdouble(0), x, ADdouble(1));
    return CppAD::CondExpGt(x, ADdouble(0), CppAD::pow(safe, power), ADdouble(0));
}

ADdouble cureRate(const ADdouble &T, const ADdouble &c)
{
    ADdouble TK = T + 273.15;
    ADdouble cc = CppAD::CondExpLt(c, ADdouble(1), c, ADdouble(1));
    cc = CppAD::CondExpGt(cc, ADdouble(0), cc, ADdouble(0));
    return (43680.1 * CppAD::exp(-7032.22 / TK) + 25819500.0 * CppAD::exp(-8865.8 / TK) * positivePower(cc, 1.135)) * positivePower(1.0 - cc, 1.537);
}

// Record one RK4 substep. Reuse the tape for all substeps and increments.
void recordCureTape(WorkerTapes &tapes)
{
    ADVector x(2), param(6);
    x[0] = 0.2;
    x[1] = 100.0;
    param[0] = 20.0;
    param[1] = 0.0;
    param[2] = 0.0;
    param[3] = 0.5;
    param[4] = 1.0;
    param[5] = 1.0;
    CppAD::Independent(x, param);

    ADdouble c = x[0], T = x[1];
    ADdouble old_T = param[0], old_c = param[1], h = param[5];
    ADdouble T1 = old_T + (T - old_T) * param[2];
    ADdouble T2 = old_T + (T - old_T) * param[3];
    ADdouble T4 = old_T + (T - old_T) * param[4];

    ADdouble k1 = cureRate(T1, c);
    ADdouble k2 = cureRate(T2, c + 0.5 * h * k1);
    ADdouble k3 = cureRate(T2, c + 0.5 * h * k2);
    ADdouble k4 = cureRate(T4, c + h * k3);
    c += h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
    c = CppAD::CondExpLt(c, ADdouble(1), c, ADdouble(1));
    c = CppAD::CondExpGt(c, old_c, c, old_c);
    ADVector y(1);
    y[0] = c;
    tapes.cure.Dependent(x, y);
    tapes.cure.optimize();
    tapes.cure_ready = true;
}

bool updateCure(double old_c, double old_T, double new_T, double dt,
                const Material &p, double &c, double *dc_dT = nullptr)
{
    c = old_c;
    if (dc_dT)
        *dc_dT = 0.0;
    if (!std::isfinite(dt) || dt < 0.0 || old_T <= -273.15 || new_T <= -273.15)
        return false;
    if (dt == 0.0 || old_c >= 1.0)
        return true;

    double TK = std::max(old_T, new_T) + 273.15;
    double rate_bound = 43680.1 * std::exp(-7032.22 / TK) + 25819500.0 * std::exp(-8865.8 / TK);
    double max_step = std::min(p.rk_dt, 0.1 / std::max(rate_bound, 1.e-15));
    double nstep = std::ceil(dt / max_step);
    if (!std::isfinite(nstep) || nstep > 100000.0)
        return false;
    int n = std::max(1, (int)nstep);
    double h = dt / n;

    WorkerTapes &tapes = workerTapes();
    if (!tapes.cure_ready)
        recordCureTape(tapes);
    Vector x(2), param(6), direction(2);
    param[0] = old_T;
    param[1] = old_c;
    param[5] = h;
    x[1] = new_T;
    direction[1] = 1.0;
    for (int i = 0; i < n; ++i)
    {
        param[2] = (double)i / n;
        param[3] = (i + 0.5) / n;
        param[4] = (i + 1.0) / n;
        x[0] = c;
        tapes.cure.new_dynamic(param);
        c = tapes.cure.Forward(0, x)[0];
        if (dc_dT)
        {
            // Propagate the temperature sensitivity through each RK4 substep.
            direction[0] = *dc_dT;
            *dc_dT = tapes.cure.Forward(1, direction)[0];
        }
    }
    return std::isfinite(c) && (!dc_dT || std::isfinite(*dc_dT));
}

// -------- Mechanical material laws --------

struct DamageLaw
{
    double f0, fu, m0, mu;
    double wf, wm;
    DamageLaw(double length, const Material &p) : wf(1.0), wm(1.0)
    {
        double E = 3900.0;
        double nu = 0.37;
        double bulk = E / (3.0 * (1.0 - 2.0 * nu));
        f0 = 1900.0 / 190000.0;
        m0 = (83.0 / E) * (1.0 - 2.0 * nu);
        fu = std::max(1.05 * f0, 2.0 * p.Gf / (1900.0 * length));
        mu = std::max(1.05 * m0, 2.0 * p.Gm / (bulk * m0 * length));
    }
};

ADdouble computeDamage(const ADdouble &k, const ADdouble &k0,
                       const ADdouble &ku)
{
    ADdouble safe = CppAD::CondExpGt(k, k0, k, k0);
    ADdouble d = ku * (safe - k0) / (safe * (ku - k0));
    d = CppAD::CondExpLt(d, ADdouble(damage_limit), d, ADdouble(damage_limit));
    return CppAD::CondExpLe(k, k0, ADdouble(0), d);
}

// Rate-independent J2 plasticity with linear isotropic hardening.
// The unpublished constitutive parameters of the benchmark are not available;
// this is a standard effective-stress return mapping.
void computePlastic(const ADVector &em, const ADVector &eth_m,
                    const ADdouble &c, const ADVector &old_ep,
                    const ADdouble &old_eqp, const ADdouble &yield0,
                    const ADdouble &hardening, ADVector &ep, ADdouble &eqp)
{
    ADVector elastic(6);
    for (int i = 0; i < 6; ++i)
        elastic[i] = em[i] - eth_m[i] - old_ep[i];

    ADVector trial = multiplyAD(C_m, elastic);
    ADVector dev = trial;
    ADdouble mean = (trial[0] + trial[1] + trial[2]) / 3.0;
    for (int i = 0; i < 3; ++i)
        dev[i] -= mean;

    ADdouble q2 = 0.0;
    for (int i = 0; i < 3; ++i)
        q2 += 1.5 * dev[i] * dev[i];
    for (int i = 3; i < 6; ++i)
        q2 += 3.0 * dev[i] * dev[i];

    // Avoid a singular sqrt derivative and division by zero at zero shear.
    ADdouble safe_q = CppAD::sqrt(CppAD::CondExpGt(q2, ADdouble(0), q2, ADdouble(1)));
    ADdouble q = CppAD::CondExpGt(q2, ADdouble(0), safe_q, ADdouble(0));
    ADdouble yield = yield0 + hardening * old_eqp;
    ADdouble dep = CppAD::CondExpGt(q, yield,
                                    (q - yield) / (3.0 * C_m[3][3] + hardening), ADdouble(0));
    dep = CppAD::CondExpGt(c, ADdouble(0), dep, ADdouble(0));

    eqp = old_eqp + dep;
    ep = old_ep;
    for (int i = 0; i < 3; ++i)
        ep[i] += 1.5 * dep * dev[i] / safe_q;
    for (int i = 3; i < 6; ++i)
        ep[i] += 3.0 * dep * dev[i] / safe_q;
}

struct LocalResponse
{
    Vector residual, sigma, sf, sm, ep, em;
    double kf, km, eqp, df, dm;
    LocalResponse() : residual(NMICRO, 0.0), sigma(6, 0.0), sf(6, 0.0),
                      sm(6, 0.0), ep(6, 0.0), em(6, 0.0), kf(0.0), km(0.0),
                      eqp(0.0), df(0.0), dm(0.0) {}
};

// Eq. (19): retain all six generalized eigenstrain components of both phases.
// The fiber damage driver is scalar, but its stiffness degradation in Eq. (11)
// acts on every stress component. No transverse eigenstrain is discarded.
// Independent variables: mu_f(6), mu_m(6), macro strain(6), T, c.
void recordMaterialTape(WorkerTapes &tapes)
{
    ADVector x(NINPUT, 0.001), param(21, 0.0);
    x[18] = 20.0;
    x[19] = 1.0;
    param[9] = 20.0;
    param[10] = 70.0;
    param[11] = 500.0;
    param[12] = 0.5;
    param[13] = 0.01;
    param[14] = 0.02;
    param[15] = 0.005;
    param[16] = 0.01;
    param[17] = 0.0;
    param[18] = 0.0;
    param[19] = 1.0;
    param[20] = 1.0;
    CppAD::Independent(x, param);

    ADVector muf(6), mum(6), macro(6), old_ep(6), ep(6);
    ADVector ef(6, 0.0), em(6, 0.0);
    ADVector eth_f(6, 0.0), eth_m(6, 0.0);
    ADVector elastic_f(6), elastic_m(6);
    for (int i = 0; i < 6; ++i)
    {
        muf[i] = x[i];
        mum[i] = x[6 + i];
        macro[i] = x[12 + i];
        old_ep[i] = param[i];
    }
    ADdouble T = x[18], c = x[19], eqp;

    // Eq. (19): independent fiber and matrix concentration equations.
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j)
        {
            ef[i] += E_f[i][j] * macro[j] + P_ff[i][j] * muf[j] + P_fm[i][j] * mum[j];
            em[i] += E_m[i][j] * macro[j] + P_mf[i][j] * muf[j] + P_mm[i][j] * mum[j];
        }

    // Eqs. (5), (9), (10): constant CTE and total chemical shrinkage.
    ADdouble deltaT = T - param[9];
    eth_f[0] = 4.5e-8 * deltaT;
    eth_f[1] = eth_f[2] = 2.0e-5 * deltaT;
    for (int i = 0; i < 3; ++i)
        eth_m[i] = 3.0e-5 * deltaT - 0.0138 * c / 3.0;

    computePlastic(em, eth_m, c, old_ep, param[6], param[10], param[11], ep, eqp);
    for (int i = 0; i < 6; ++i)
    {
        elastic_f[i] = ef[i] - eth_f[i];
        elastic_m[i] = em[i] - eth_m[i] - ep[i];
    }

    // Eqs. (12)-(16): axial fiber strain and matrix elastic volumetric strain.
    ADdouble kf = CppAD::CondExpLt(ef[0], ADdouble(0),
                                   -param[12] * ef[0], ef[0]);
    kf = CppAD::CondExpGt(kf, param[7], kf, param[7]);
    ADdouble km = elastic_m[0] + elastic_m[1] + elastic_m[2];
    km = CppAD::CondExpGt(km, param[8], km, param[8]);
    km = CppAD::CondExpGt(c, ADdouble(0), km, param[8]);

    ADdouble df_eq = computeDamage(kf, param[13], param[14]);
    ADdouble dm_eq = computeDamage(km, param[15], param[16]);
    // Optional numerical viscosity; zero eta gives rate-independent damage.
    ADdouble df = (1.0 - param[19]) * param[17] + param[19] * df_eq;
    ADdouble dm = (1.0 - param[20]) * param[18] + param[20] * dm_eq;
    ADdouble factor_f = 1.0 - df, factor_m = c * (1.0 - dm);

    ADVector sf = multiplyAD(C_f, elastic_f);
    ADVector sm = multiplyAD(C_m, elastic_m);
    ADVector y(47, 0.0);

    for (int i = 0; i < 6; ++i)
    {
        // Eqs. (11), (15): write the nonlinear law as
        // sigma = C_ref * (epsilon - mu), and enforce the equivalent mu.
        y[i] = muf[i] - (ef[i] - factor_f * elastic_f[i]);
        y[6 + i] = mum[i] - (em[i] - factor_m * elastic_m[i]);

        // Eq. (20): macroscopic stress from independent RVE FEM coefficients.
        for (int j = 0; j < 6; ++j)
            y[12 + i] += L_c[i][j] * macro[j] + A_f[i][j] * muf[j] + A_m[i][j] * mum[j];

        y[18 + i] = factor_f * sf[i];
        y[24 + i] = factor_m * sm[i];
        y[30 + i] = ep[i];
        y[36 + i] = em[i];
    }
    y[42] = kf;
    y[43] = km;
    y[44] = eqp;
    y[45] = df;
    y[46] = dm;
    tapes.material.Dependent(x, y);
    tapes.material.optimize();
    tapes.material_ready = true;
}

CppAD::ADFun<double> &prepareMaterialTape(const Vector &mu, const Vector &macro,
                                          double T, double c, const History &old, const Material &p,
                                          const DamageLaw &dl, Vector &x)
{
    WorkerTapes &tapes = workerTapes();
    if (!tapes.material_ready)
        recordMaterialTape(tapes);

    x.resize(NINPUT);
    Vector param(21);
    for (int i = 0; i < 6; ++i)
    {
        x[i] = mu[i];
        x[6 + i] = mu[6 + i];
        x[12 + i] = macro[i];
        param[i] = old.ep[i];
    }
    x[18] = T;
    x[19] = c;
    param[6] = old.eqp;
    param[7] = old.kf;
    param[8] = old.km;
    param[9] = p.Tref;
    param[10] = p.yield;
    param[11] = p.hardening;
    param[12] = p.compression;
    param[13] = dl.f0;
    param[14] = dl.fu;
    param[15] = dl.m0;
    param[16] = dl.mu;
    param[17] = old.df;
    param[18] = old.dm;
    param[19] = dl.wf;
    param[20] = dl.wm;
    tapes.material.new_dynamic(param);
    return tapes.material;
}

LocalResponse computeResidual(const Vector &mu, const Vector &macro,
                              double T, double c, const History &old,
                              const Material &p, const DamageLaw &dl)
{
    Vector x;
    CppAD::ADFun<double> &f = prepareMaterialTape(mu, macro, T, c, old, p, dl, x);
    Vector y = f.Forward(0, x);
    LocalResponse out;
    for (int i = 0; i < NMICRO; ++i)
        out.residual[i] = y[i];
    for (int i = 0; i < 6; ++i)
    {
        out.sigma[i] = y[12 + i];
        out.sf[i] = y[18 + i];
        out.sm[i] = y[24 + i];
        out.ep[i] = y[30 + i];
        out.em[i] = y[36 + i];
    }
    out.kf = y[42];
    out.km = y[43];
    out.eqp = y[44];
    out.df = y[45];
    out.dm = y[46];
    return out;
}

// Micro Newton Jacobian: CppAD derivatives of both phase equations.
void computeMicroJacobian(const Vector &mu, const Vector &macro, double T,
                          double c, const History &old, const Material &p,
                          const DamageLaw &dl, Matrix &J)
{
    Vector x;
    CppAD::ADFun<double> &f = prepareMaterialTape(mu, macro, T, c, old, p, dl, x);
    f.Forward(0, x);
    Vector direction(NINPUT, 0.0);
    J = zeroMatrix(NMICRO, NMICRO);
    for (int j = 0; j < NMICRO; ++j)
    {
        direction[j] = 1.0;
        Vector dy = f.Forward(1, direction);
        direction[j] = 0.0;
        for (int i = 0; i < NMICRO; ++i)
            J[i][j] = dy[i];
    }
}

bool solveMicro(const Vector &macro, double T, double c, const History &old,
                const Material &p, const DamageLaw &dl,
                Vector &mu, LocalResponse &response)
{
    double tolerance = 2.e-11 * std::max(1.0, maxNorm(macro));
    mu = old.mu;
    for (int attempt = 0; attempt < 2; ++attempt)
    {
        if (attempt == 1)
            mu.assign(NMICRO, 0.0);
        for (int iter = 0; iter < 50; ++iter)
        {
            response = computeResidual(mu, macro, T, c, old, p, dl);
            double norm = maxNorm(response.residual);
            if (norm < tolerance)
                return true;
            Matrix J;
            computeMicroJacobian(mu, macro, T, c, old, p, dl, J);
            Vector rhs(NMICRO), delta;
            for (int i = 0; i < NMICRO; ++i)
                rhs[i] = -response.residual[i];
            if (!solveLinearSystem(J, rhs, delta))
                break;
            double factor = 1.0;
            bool accepted = false;
            while (factor >= 1.0 / 4096.0)
            {
                Vector trial = mu;
                for (int i = 0; i < NMICRO; ++i)
                    trial[i] += factor * delta[i];
                LocalResponse check = computeResidual(trial, macro, T, c, old, p, dl);
                if (maxNorm(check.residual) < norm)
                {
                    mu = trial;
                    accepted = true;
                    break;
                }
                factor *= 0.5;
            }
            if (!accepted)
                break;
        }
    }
    return false;
}

struct PointResponse
{
    History h;
    Vector sigma, sf, sm, dsdt, ddmde;
    Matrix tangent;
    double df, dm, ddmdt, dc_dT;
    PointResponse() : sigma(6, 0.0), sf(6, 0.0), sm(6, 0.0), dsdt(6, 0.0),
                      ddmde(6, 0.0), tangent(6, Vector(6, 0.0)), df(0.0), dm(0.0),
                      ddmdt(0.0), dc_dT(0.0) {}
};

// Consistent tangent using CppAD and implicit differentiation of Eq. (19).
bool computeMacroTangent(const Vector &mu, const Vector &macro, double T,
                         double c, const History &old, const Material &p,
                         const DamageLaw &dl, PointResponse &out)
{
    Vector x;
    CppAD::ADFun<double> &f = prepareMaterialTape(mu, macro, T, c, old, p, dl, x);
    Vector derivative = f.Jacobian(x);
    Matrix J = zeroMatrix(NMICRO, NMICRO);
    for (int i = 0; i < NMICRO; ++i)
        for (int k = 0; k < NMICRO; ++k)
            J[i][k] = derivative[i * NINPUT + k];

    for (int j = 0; j < 7; ++j)
    {
        int col = 12 + j;
        Vector rhs(NMICRO), dmu;
        for (int i = 0; i < NMICRO; ++i)
        {
            rhs[i] = -derivative[i * NINPUT + col];
            if (j == 6)
                rhs[i] -= derivative[i * NINPUT + 19] * out.dc_dT;
        }
        if (!solveLinearSystem(J, rhs, dmu))
            return false;
        for (int i = 0; i < 6; ++i)
        {
            int row = (12 + i) * NINPUT;
            double value = derivative[row + col];
            if (j == 6)
                value += derivative[row + 19] * out.dc_dT;
            for (int k = 0; k < NMICRO; ++k)
                value += derivative[row + k] * dmu[k];
            if (j < 6)
                out.tangent[i][j] = value;
            else
                out.dsdt[i] = value;
        }

        int row = 46 * NINPUT;
        double value = derivative[row + col];
        if (j == 6)
            value += derivative[row + 19] * out.dc_dT;
        for (int k = 0; k < NMICRO; ++k)
            value += derivative[row + k] * dmu[k];
        if (j < 6)
            out.ddmde[j] = value;
        else
            out.ddmdt = value;
    }
    for (int i = 0; i < 6; ++i)
        if (!std::isfinite(maxNorm(out.tangent[i])))
            return false;
    return std::isfinite(maxNorm(out.dsdt)) && std::isfinite(maxNorm(out.ddmde)) && std::isfinite(out.ddmdt);
}

bool material_stress(const Vector &macro, double T, double old_T, double dt,
                     const History &old, const Material &p, const DamageLaw &dl,
                     PointResponse &out, bool need_tangent)
{
    double c;
    if (!updateCure(old.c, old_T, T, dt, p, c, need_tangent ? &out.dc_dT : nullptr))
        return false;
    Vector mu;
    LocalResponse response;
    DamageLaw law = dl;
    law.wf = p.eta_f > 0.0 ? dt / (dt + p.eta_f) : 1.0;
    law.wm = p.eta_m > 0.0 ? dt / (dt + p.eta_m) : 1.0;
    if (!solveMicro(macro, T, c, old, p, law, mu, response))
        return false;

    out.h.initialized = true;
    out.h.c = c;
    out.h.kf = response.kf;
    out.h.km = response.km;
    out.h.eqp = response.eqp;
    out.h.df = response.df;
    out.h.dm = response.dm;
    out.h.ep = response.ep;
    out.h.em = response.em;
    out.h.mu = mu;
    out.sigma = response.sigma;
    out.sf = response.sf;
    out.sm = response.sm;
    out.df = response.df;
    out.dm = response.dm;

    if (need_tangent)
        return computeMacroTangent(mu, macro, T, c, old, p, law, out);
    return true;
}

// -------- Thermal ROH --------

struct ThermalResponse
{
    Matrix k, dk;
    ThermalResponse() : k(3, Vector(3, 0.0)), dk(3, Vector(3, 0.0)) {}
};

bool material_heat(double damage_m, const Material &p, ThermalResponse &out)
{
    // Eqs. (7), (8): eta = h * phase temperature gradient.
    // Fiber conductivity is unchanged, so h_f = 0.
    Vector hf(3, 0.0), hm(3, 0.0), dhm(3, 0.0);
    for (int i = 0; i < 3; ++i)
    {
        dhm[i] = 1.0 - p.k_air / K_m[i][i];
        hm[i] = damage_m * dhm[i];
    }
    // Eq. (17): six unknowns, eta_f and eta_m.
    Matrix J = zeroMatrix(6, 6);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
        {
            J[i][j] = (i == j ? 1.0 : 0.0) - hf[i] * P_tff[i][j];
            J[i][3 + j] = -hf[i] * P_tfm[i][j];
            J[3 + i][j] = -hm[i] * P_tmf[i][j];
            J[3 + i][3 + j] = (i == j ? 1.0 : 0.0) - hm[i] * P_tmm[i][j];
        }

    // Solve three unit macro temperature gradient cases at the current damage.
    for (int j = 0; j < 3; ++j)
    {
        Vector b(6, 0.0), eta, deta, db(6, 0.0);
        for (int i = 0; i < 3; ++i)
        {
            b[i] = hf[i] * E_tf[i][j];
            b[3 + i] = hm[i] * E_tm[i][j];
        }
        if (!solveLinearSystem(J, b, eta))
            return false;

        // Implicit differentiation with respect to matrix damage.
        for (int i = 0; i < 3; ++i)
        {
            double gm = E_tm[i][j];
            for (int k = 0; k < 3; ++k)
                gm += P_tmf[i][k] * eta[k] + P_tmm[i][k] * eta[3 + k];
            db[3 + i] = dhm[i] * gm;
        }
        if (!solveLinearSystem(J, db, deta))
            return false;

        // Eq. (18): negative heat flux from the precomputed RVE FEM tensors.
        for (int i = 0; i < 3; ++i)
        {
            out.k[i][j] = D_c[i][j];
            out.dk[i][j] = 0.0;
            for (int k = 0; k < 3; ++k)
            {
                out.k[i][j] += A_tf[i][k] * eta[k] + A_tm[i][k] * eta[3 + k];
                out.dk[i][j] += A_tf[i][k] * deta[k] + A_tm[i][k] * deta[3 + k];
            }
        }
    }
    return true;
}

// -------- 20-node element, shape functions and Gaussian quadrature --------

const int node_sign[20][3] =
    {
        {-1, -1, -1}, {1, -1, -1}, {1, 1, -1}, {-1, 1, -1}, {-1, -1, 1}, {1, -1, 1}, {1, 1, 1}, {-1, 1, 1}, {0, -1, -1}, {1, 0, -1}, {0, 1, -1}, {-1, 0, -1}, {0, -1, 1}, {1, 0, 1}, {0, 1, 1}, {-1, 0, 1}, {-1, -1, 0}, {1, -1, 0}, {1, 1, 0}, {-1, 1, 0}};

void shapeFunc3D(const Vector &xi, Vector &N, Matrix &dN)
{
    N.assign(20, 0.0);
    dN = zeroMatrix(20, 3);

    for (int a = 0; a < 20; ++a)
    {
        int edge = -1;
        double A[3];
        for (int i = 0; i < 3; ++i)
        {
            A[i] = 1.0 + node_sign[a][i] * xi[i];
            if (node_sign[a][i] == 0)
                edge = i;
        }

        if (edge < 0)
        {
            double B = -2.0;
            for (int i = 0; i < 3; ++i)
                B += node_sign[a][i] * xi[i];
            N[a] = A[0] * A[1] * A[2] * B / 8.0;

            for (int i = 0; i < 3; ++i)
            {
                double product = 1.0;
                for (int j = 0; j < 3; ++j)
                    if (j != i)
                        product *= A[j];
                dN[a][i] = node_sign[a][i] * product * (B + A[i]) / 8.0;
            }
        }
        else
        {
            double product = 1.0;
            for (int i = 0; i < 3; ++i)
                if (i != edge)
                    product *= A[i];
            N[a] = (1.0 - xi[edge] * xi[edge]) * product / 4.0;

            for (int i = 0; i < 3; ++i)
            {
                if (i == edge)
                    dN[a][i] = -0.5 * xi[edge] * product;
                else
                {
                    double value = 1.0;
                    for (int j = 0; j < 3; ++j)
                        if (j != i && j != edge)
                            value *= A[j];
                    dN[a][i] = 0.25 * (1.0 - xi[edge] * xi[edge]) * node_sign[a][i] * value;
                }
            }
        }
    }
}

Matrix rotationMatrix(double angle)
{
    double theta = angle * PI / 180.0;
    double c = std::cos(theta), s = std::sin(theta);
    Matrix R = zeroMatrix(3, 3);
    R[0][0] = c;
    R[0][1] = s;
    R[1][0] = -s;
    R[1][1] = c;
    R[2][2] = 1.0;
    return R;
}

Vector globalStress(const Vector &local, const Matrix &R)
{
    Matrix S = zeroMatrix(3, 3);
    S[0][0] = local[0];
    S[1][1] = local[1];
    S[2][2] = local[2];
    S[0][1] = S[1][0] = local[3];
    S[0][2] = S[2][0] = local[4];
    S[1][2] = S[2][1] = local[5];

    Matrix global = zeroMatrix(3, 3);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 3; ++k)
                for (int l = 0; l < 3; ++l)
                    global[i][j] += R[k][i] * S[k][l] * R[l][j];

    Vector result(6, 0.0);
    result[0] = global[0][0];
    result[1] = global[1][1];
    result[2] = global[2][2];
    result[3] = global[0][1];
    result[4] = global[0][2];
    result[5] = global[1][2];
    return result;
}

double determinant3D(const Matrix &J)
{
    return J[0][0] * (J[1][1] * J[2][2] - J[1][2] * J[2][1]) - J[0][1] * (J[1][0] * J[2][2] - J[1][2] * J[2][0]) + J[0][2] * (J[1][0] * J[2][1] - J[1][1] * J[2][0]);
}

struct GaussPoint
{
    Vector N;
    Matrix grad, B;
    double weight;
    GaussPoint() : N(20, 0.0), grad(20, Vector(3, 0.0)),
                   B(60, Vector(6, 0.0)), weight(0.0) {}
};

bool buildGaussPoints(const double *coords, int mcrd, const Matrix &R,
                      std::vector<GaussPoint> &points, double &volume)
{
    const double x[3] = {-0.7745966692414834, 0.0, 0.7745966692414834};
    const double w[3] = {5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0};
    points.assign(NINPT, GaussPoint());
    volume = 0.0;
    int gp = 0;

    // The 27 integration points are numbered x-fastest, then y, then z.
    for (int iz = 0; iz < 3; ++iz)
        for (int iy = 0; iy < 3; ++iy)
            for (int ix = 0; ix < 3; ++ix)
            {
                GaussPoint &g = points[gp++];
                Vector xi(3, 0.0);
                xi[0] = x[ix];
                xi[1] = x[iy];
                xi[2] = x[iz];
                Matrix dN;
                shapeFunc3D(xi, g.N, dN);

                Matrix J = zeroMatrix(3, 3);
                for (int a = 0; a < NNODE; ++a)
                    for (int i = 0; i < 3; ++i)
                        for (int j = 0; j < 3; ++j)
                            J[i][j] += coords[a * mcrd + i] * dN[a][j];

                double detJ = determinant3D(J);
                if (!std::isfinite(detJ) || detJ <= 0.0)
                    return false;

                Matrix JT = zeroMatrix(3, 3);
                for (int i = 0; i < 3; ++i)
                    for (int j = 0; j < 3; ++j)
                        JT[i][j] = J[j][i];

                for (int a = 0; a < NNODE; ++a)
                {
                    Vector grad_global;
                    if (!solveLinearSystem(JT, dN[a], grad_global))
                        return false;
                    g.grad[a] = multiply(R, grad_global);

                    double dx = g.grad[a][0];
                    double dy = g.grad[a][1];
                    double dz = g.grad[a][2];
                    for (int i = 0; i < 3; ++i)
                    {
                        Vector &B = g.B[3 * a + i];
                        B[0] = R[0][i] * dx;
                        B[1] = R[1][i] * dy;
                        B[2] = R[2][i] * dz;
                        B[3] = R[0][i] * dy + R[1][i] * dx;
                        B[4] = R[0][i] * dz + R[2][i] * dx;
                        B[5] = R[1][i] * dz + R[2][i] * dy;
                    }
                }

                g.weight = detJ * w[ix] * w[iy] * w[iz];
                volume += g.weight;
            }
    return true;
}

// -------- State variables retained by the real UEL --------

void writeState(double *s, const PointResponse &p, double T, double source,
                const Vector &flux, const Matrix &R)
{
    s[0] = p.h.c;
    s[1] = p.h.kf;
    s[2] = p.h.km;
    s[3] = p.h.eqp;
    Vector sigma_global = globalStress(p.sigma, R);
    for (int i = 0; i < 6; ++i)
    {
        s[4 + i] = p.h.ep[i];
        s[10 + i] = p.h.em[i];
        s[16 + i] = sigma_global[i];
        s[22 + i] = p.sf[i];
        s[28 + i] = p.sm[i];
        s[42 + i] = p.h.mu[i];
        s[48 + i] = p.h.mu[6 + i];
    }
    s[34] = p.df;
    s[35] = p.dm;
    s[36] = T;
    s[37] = source;
    for (int i = 0; i < 3; ++i)
    {
        s[38 + i] = 0.0;
        for (int j = 0; j < 3; ++j)
            s[38 + i] += R[j][i] * flux[j];
    }
    s[41] = 1.0;
}

// -------- Element residual and Jacobian --------

bool assembleElement(const double *coords, int mcrd, const double *U,
                     const double *DU, double dt, const Material &mat,
                     const double *old_state, double *new_state,
                     double *RHS, double *AMATRX, bool need_tangent)
{
    Matrix R = rotationMatrix(mat.angle);
    std::vector<GaussPoint> points;
    double volume;
    if (!buildGaussPoints(coords, mcrd, R, points, volume))
        return false;

    DamageLaw law(std::cbrt(volume), mat);
    double capacity = 1.e-6 * (fiber_fraction * mat.rho_f * mat.cp_f + matrix_fraction * mat.rho_m * mat.cp_m);
    double Hvol = 1.e-6 * matrix_fraction * mat.rho_m * mat.heat;
    double invdt = dt > 0.0 ? 1.0 / dt : 0.0;

    for (int gp = 0; gp < NINPT; ++gp)
    {
        GaussPoint &g = points[gp];
        History old = readState(old_state + gp * NSVINT, mat);
        Vector strain(6, 0.0), gradT(3, 0.0);
        double T = 0.0, old_T = 0.0;

        // Interpolate total displacement and temperature at this point.
        for (int a = 0; a < NNODE; ++a)
        {
            T += g.N[a] * U[4 * a + 3];
            old_T += g.N[a] * (U[4 * a + 3] - DU[4 * a + 3]);
            for (int i = 0; i < 3; ++i)
            {
                gradT[i] += g.grad[a][i] * U[4 * a + 3];
                for (int k = 0; k < 6; ++k)
                    strain[k] += g.B[3 * a + i][k] * U[4 * a + i];
            }
        }

        PointResponse stress;
        if (!material_stress(strain, T, old_T, dt, old, mat, law, stress, need_tangent))
            return false;
        ThermalResponse heat;
        if (!material_heat(stress.dm, mat, heat))
            return false;

        Vector Kgrad = multiply(heat.k, gradT);
        Vector dKgrad = multiply(heat.dk, gradT);
        Vector flux(3, 0.0);
        for (int i = 0; i < 3; ++i)
            flux[i] = -Kgrad[i];

        double source = Hvol * (stress.h.c - old.c) * invdt;
        double storage = capacity * (T - old_T) * invdt - source;
        double storage_T = (capacity - Hvol * stress.dc_dT) * invdt;

        writeState(new_state + gp * NSVINT, stress, T, source, flux, R);
        double wt = g.weight;

        // Mechanical and thermal residuals.
        for (int a = 0; a < NNODE; ++a)
        {
            for (int i = 0; i < 3; ++i)
                RHS[4 * a + i] -= dot(g.B[3 * a + i], stress.sigma) * wt;
            RHS[4 * a + 3] -= (g.N[a] * storage + dot(g.grad[a], Kgrad)) * wt;
        }

        if (!need_tangent)
            continue;

        // Four tangent blocks: Kuu, KTu, KuT, KTT.
        // AMATRX uses Abaqus/Fortran column-major storage.
        for (int b = 0; b < NNODE; ++b)
        {
            for (int j = 0; j < 3; ++j)
            {
                int col = 4 * b + j;
                Vector D_B = multiply(stress.tangent, g.B[3 * b + j]);
                double dd = dot(stress.ddmde, g.B[3 * b + j]);

                for (int a = 0; a < NNODE; ++a)
                {
                    for (int i = 0; i < 3; ++i)
                        AMATRX[4 * a + i + NDOFEL * col] += dot(g.B[3 * a + i], D_B) * wt;
                    AMATRX[4 * a + 3 + NDOFEL * col] += dot(g.grad[a], dKgrad) * dd * wt;
                }
            }

            int col = 4 * b + 3;
            Vector K_B = multiply(heat.k, g.grad[b]);
            for (int a = 0; a < NNODE; ++a)
            {
                for (int i = 0; i < 3; ++i)
                    AMATRX[4 * a + i + NDOFEL * col] += dot(g.B[3 * a + i], stress.dsdt) * g.N[b] * wt;

                AMATRX[4 * a + 3 + NDOFEL * col] += (g.N[a] * storage_T * g.N[b] + dot(g.grad[a], K_B) + dot(g.grad[a], dKgrad) * stress.ddmdt * g.N[b]) * wt;
            }
        }
    }
    return true;
}

// -------- Shared result buffer for C3D20T visualization elements --------
//
// The real UEL is the only element contributing to the governing equations.
// Decoy label = real UEL label + the offset in decoy material PROPS[0].
// The mutex protects the buffer in shared-memory threaded execution.

std::vector<Vector> SIGOUT;
std::mutex SIGOUT_mutex;

void saveOutput(int element, int step, int increment, const double *state)
{
    Vector data(NINPT * NSDV, 0.0);
    for (int gp = 0; gp < NINPT; ++gp)
    {
        const double *s = state + gp * NSVINT;
        int offset = gp * NSDV;
        for (int i = 0; i < 6; ++i)
        {
            data[offset + i] = s[16 + i];      // SDV1-6: macro stress (global)
            data[offset + 13 + i] = s[22 + i]; // SDV14-19: fiber stress (local)
            data[offset + 19 + i] = s[28 + i]; // SDV20-25: matrix stress (local)
            data[offset + 25 + i] = s[4 + i];  // SDV26-31: plastic strain (local)
            data[offset + 33 + i] = s[10 + i]; // SDV34-39: matrix strain (local)
        }
        for (int i = 0; i < 3; ++i)
            data[offset + 6 + i] = s[38 + i]; // SDV7-9: heat flux (global)
        data[offset + 9] = s[0];              // SDV10: cure
        data[offset + 10] = s[34];            // SDV11: fiber damage
        data[offset + 11] = s[35];            // SDV12: matrix damage
        data[offset + 12] = s[3];             // SDV13: equivalent plastic strain
        data[offset + 31] = s[36];            // SDV32: temperature
        data[offset + 32] = s[37];            // SDV33: heat source rate
        data[offset + 39] = s[1];             // SDV40: fiber damage history
        data[offset + 40] = s[2];             // SDV41: matrix damage history
        data[offset + 41] = step;             // SDV42: source step
        data[offset + 42] = increment;        // SDV43: source increment
    }

    std::lock_guard<std::mutex> lock(SIGOUT_mutex);
    if ((int)SIGOUT.size() <= element)
        SIGOUT.resize(element + 1);
    SIGOUT[element] = data;
}

bool readOutput(int element, int gp, double *statev)
{
    std::lock_guard<std::mutex> lock(SIGOUT_mutex);
    if (element <= 0 || element >= (int)SIGOUT.size() || gp < 0 || gp >= NINPT || (int)SIGOUT[element].size() != NINPT * NSDV)
        return false;

    for (int i = 0; i < NSDV; ++i)
        statev[i] = SIGOUT[element][gp * NSDV + i];
    return true;
}

// -------- UMAT and UMATHT: visualization only --------

extern "C" void FOR_NAME(umat, UMAT)(double *stress, double *statev, double *ddsdde,
                                     double *sse, double *spd, double *scd, double *rpl,
                                     double *ddsddt, double *drplde, double *drpldt,
                                     double *strain, double *dstrain, double *time, double *dtime,
                                     double *temp, double *dtemp, double *predef, double *dpred, char *cmname,
                                     int *ndi, int *nshr, int *ntens, int *nstatv, double *props,
                                     int *nprops, double *coords, double *drot, double *pnewdt,
                                     double *celent, double *dfgrd0, double *dfgrd1,
                                     int *noel, int *npt, int *layer, int *kspt, int *jstep, int *kinc)
{
    if (*nprops < 2 || *nstatv < NSDV || *npt < 1 || *npt > NINPT)
    {
        std::fprintf(stderr, "Invalid visualization material configuration.\n");
        std::abort();
    }

    int elem = *noel - (int)std::lround(props[0]);
    int gp = *npt - 1;

    if (elem <= 0)
    {
        std::fprintf(stderr, "Invalid decoy-to-UEL element mapping.\n");
        std::abort();
    }

    // If this is the first call before the UEL, initialize the visible state.
    if (!readOutput(elem, gp, statev))
    {
        if (statev[41] == 0.0 && statev[42] == 0.0)
        {
            for (int i = 0; i < NSDV; ++i)
                statev[i] = 0.0;
            statev[9] = props[1];
            statev[31] = *temp;
        }
    }

    // Zero stiffness AND stress, so the decoy contributes no mechanical force.
    for (int i = 0; i < *ntens; ++i)
    {
        stress[i] = 0.0;
        ddsddt[i] = 0.0;
        drplde[i] = 0.0;
    }
    for (int i = 0; i < (*ntens) * (*ntens); ++i)
        ddsdde[i] = 0.0;
    *sse = *spd = *scd = *rpl = *drpldt = 0.0;
}

extern "C" void FOR_NAME(umatht, UMATHT)(double *u, double *dudt, double *dudg,
                                         double *flux, double *dfdt, double *dfdg, double *statev,
                                         double *temp, double *dtemp, double *dtemdx, double *time, double *dtime,
                                         double *predef, double *dpred, char *cmname, int *ntgrd, int *nstatv,
                                         double *props, int *nprops, double *coords, double *pnewdt,
                                         int *noel, int *npt, int *layer, int *kspt, int *kstep, int *kinc)
{
    // Do not overwrite STATEV written by UMAT.
    // Zero energy, capacity, heat flux and all thermal derivatives.
    *u = 0.0;
    *dudt = 0.0;
    for (int i = 0; i < *ntgrd; ++i)
    {
        dudg[i] = 0.0;
        flux[i] = 0.0;
        dfdt[i] = 0.0;
    }
    for (int i = 0; i < (*ntgrd) * (*ntgrd); ++i)
        dfdg[i] = 0.0;
}

// -------- Abaqus UEL --------

extern "C" void FOR_NAME(uel, UEL)(double *RHS, double *AMATRX, double *SVARS,
                                   double *ENERGY, int *ndofel, int *NRHS, int *nsvars,
                                   double *PROPS, int *nprops, double *COORDS, int *MCRD, int *nnode,
                                   double *U, double *DU, double *V, double *A, int *JTYPE,
                                   double *TIME, double *DTIME, int *KSTEP, int *KINC, int *JELEM,
                                   double *PARAMS, int *NDLOAD, int *JDLTYP, double *ADLMAG,
                                   double *PREDEF, int *NPREDF, int *LFLAGS, int *MLVARX,
                                   double *DDLMAG, int *MDLOAD, double *PNEWDT,
                                   int *JPROPS, int *NJPROP, double *PERIOD)
{
    bindCppadThread(get_thread_id());

    for (int i = 0; i < (*MLVARX) * (*NRHS); ++i)
        RHS[i] = 0.0;
    for (int i = 0; i < (*ndofel) * (*ndofel); ++i)
        AMATRX[i] = 0.0;

    if (*ndofel != NDOFEL || *nnode != NNODE || *nsvars != NSVARS || *nprops != NPROPS || *MCRD < 3 || *NRHS != 1 || *NDLOAD != 0 || LFLAGS[1] != 0 || (LFLAGS[0] != 72 && LFLAGS[0] != 73))
    {
        std::fprintf(stderr, "Unsupported UEL configuration, element %d.\n", *JELEM);
        std::abort();
    }

    int request = LFLAGS[2];
    if (request != 1 && request != 2 && request != 5)
        return;

    Material mat;
    if (!readMaterial(PROPS, mat, *nprops))
    {
        std::fprintf(stderr, "Invalid UEL properties, element %d.\n", *JELEM);
        std::abort();
    }

    Vector new_state(NSVARS, 0.0);
    double dt = (*KINC == 0) ? 0.0 : *DTIME;
    bool ok = assembleElement(COORDS, *MCRD, U, DU, dt, mat, SVARS,
                              new_state.data(), RHS, AMATRX, request != 5);

    if (!ok)
    {
        // A failed trial must not overwrite the committed SVARS or SIGOUT.
        for (int i = 0; i < (*MLVARX) * (*NRHS); ++i)
            RHS[i] = 0.0;
        for (int i = 0; i < NDOFEL * NDOFEL; ++i)
            AMATRX[i] = 0.0;
        *PNEWDT = std::min(*PNEWDT, 0.25);
        std::fprintf(stderr, "UEL element %d, increment %d: cutback requested.\n", *JELEM, *KINC);
        return;
    }

    if (request == 1)
    {
        for (int i = 0; i < NSVARS; ++i)
            SVARS[i] = new_state[i];
        saveOutput(*JELEM, *KSTEP, *KINC, SVARS);
    }
    if (request == 2)
        for (int i = 0; i < (*MLVARX) * (*NRHS); ++i)
            RHS[i] = 0.0;
}
