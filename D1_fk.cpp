#pragma once
#include <array>
#include <cmath>

namespace d1 {

using Mat4 = std::array<double, 16>;           // row-major 4x4

inline Mat4 identity() {
    return {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
}

inline Mat4 mul(const Mat4& A, const Mat4& B) {
    Mat4 C{};
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            double s = 0;
            for (int k = 0; k < 4; ++k) s += A[4*i+k] * B[4*k+j];
            C[4*i+j] = s;
        }
    return C;
}

// Modified (Craig) DH: Rx(alpha) Dx(a) Rz(theta) Dz(d)
inline Mat4 mdh(double alpha, double a, double d, double theta) {
    const double ca = std::cos(alpha), sa = std::sin(alpha);
    const double ct = std::cos(theta), st = std::sin(theta);
    return { ct,     -st,     0,   a,
             st*ca,  ct*ca,  -sa, -sa*d,
             st*sa,  ct*sa,   ca,  ca*d,
             0,      0,       0,   1 };
}

// [alpha, a, d, theta_offset]
constexpr double PI = 3.14159265358979323846;
constexpr double DH[6][4] = {
    {0,       0,       0.1096,  PI    },
    {PI/2,    0,      -0.0280,  PI/2  },
    {0,       0.2693,  0.0266, -PI    },
    {PI/2,   -0.042,   0.1979, -PI    },
    {PI/2,    0.0001,  0.0001,  0     },
    {PI/2,   -0.0011, -0.0825,  PI    },
};

// T[0] = base, T[i] = pose of joint frame i. Writes all 7 transforms.
inline void fk(const double q[6], std::array<Mat4, 7>& T, const Mat4& T_base = identity()) {
    T[0] = T_base;
    for (int i = 0; i < 6; ++i)
        T[i+1] = mul(T[i], mdh(DH[i][0], DH[i][1], DH[i][2], q[i] + DH[i][3]));
}

}  // namespace d1