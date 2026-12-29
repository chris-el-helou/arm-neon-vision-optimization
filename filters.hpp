#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <vector>
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define VISION_NEON 1
#else
#define VISION_NEON 0
#endif

namespace vision {
using Byte = std::uint8_t;
using Buffer = std::vector<Byte>;
enum Method { FullSort, Network, Neon, Parallel };

inline void compare(Byte& a, Byte& b) {
    if (a > b) std::swap(a, b);
}
#if VISION_NEON
inline void compare(uint8x16_t& a, uint8x16_t& b) {
    const auto lo = vminq_u8(a, b);
    b = vmaxq_u8(a, b);
    a = lo;
}
#endif

// The same 19 compare-exchanges select the fifth order statistic in each lane.
// Only p[4] is guaranteed to be in its sorted position.
template<class T> inline T median9(T (&p)[9]) {
    compare(p[1],p[2]); compare(p[4],p[5]); compare(p[7],p[8]);
    compare(p[0],p[1]); compare(p[3],p[4]); compare(p[6],p[7]);
    compare(p[1],p[2]); compare(p[4],p[5]); compare(p[7],p[8]);
    compare(p[0],p[3]); compare(p[5],p[8]); compare(p[4],p[7]);
    compare(p[3],p[6]); compare(p[1],p[4]); compare(p[2],p[5]);
    compare(p[4],p[7]); compare(p[4],p[2]); compare(p[6],p[4]);
    compare(p[4],p[2]);
    return p[4];
}

// All buffers are tightly packed. A fresh pipeline has zeroed output borders.
class Pipeline {
    const int w, h;
public:
    Buffer gray, filtered, edges;
    Pipeline(int width, int height) : w(width), h(height),
        gray(w*h), filtered(w*h), edges(w*h) {}

    void run(const Buffer& bgr, Method method) {
        if (bgr.size() != gray.size()*3) std::abort();
        // Keep grayscale and Sobel identical across variants to isolate median cost.
        #pragma omp parallel for schedule(static) if(method == Parallel)
        for (int i=0; i<w*h; ++i) {
            const Byte* p = bgr.data()+3*i;
            gray[i] = (29*p[0]+150*p[1]+77*p[2]) >> 8;
        }
        #pragma omp parallel for schedule(static) if(method == Parallel)
        for (int y=1; y<h-1; ++y) {
            int x=1;
#if VISION_NEON
            if (method == Neon || method == Parallel) {
                // Last load touches column x+16. Reserve one right-hand halo pixel.
                for (; x+16<w; x+=16) {
                    uint8x16_t p[9];
                    for (int k=0; k<9; ++k)
                        p[k] = vld1q_u8(gray.data()+(y-1+k/3)*w+x-1+k%3);
                    vst1q_u8(filtered.data()+y*w+x, median9(p));
                }
            }
#endif
            for (; x<w-1; ++x) {
                Byte p[9];
                for (int k=0; k<9; ++k)
                    p[k] = gray[(y-1+k/3)*w+x-1+k%3];
                if (method == FullSort) {
                    std::sort(p,p+9);
                    filtered[y*w+x] = p[4];
                } else {
                    filtered[y*w+x] = median9(p);
                }
            }
        }
        #pragma omp parallel for schedule(static) if(method == Parallel)
        for (int y=1; y<h-1; ++y) {
            for (int x=1; x<w-1; ++x) {
                const Byte* p = filtered.data()+y*w+x;
                int gx = p[-w+1]+2*p[1]+p[w+1]-p[-w-1]-2*p[-1]-p[w-1];
                int gy = p[w-1]+2*p[w]+p[w+1]-p[-w-1]-2*p[-w]-p[-w+1];
                edges[y*w+x] = std::abs(gx)+std::abs(gy)>80 ? 255 : 0;
            }
        }
    }
};
}
