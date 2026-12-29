#include "filters.hpp"
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <omp.h>
using namespace vision;

Buffer scene(int w, int h) {
    // Synthetic camera target with impulse noise, generated outside the timer.
    std::mt19937 rng(42);
    Buffer bgr(w*h*3);
    for (int y=0; y<h; ++y) for (int x=0; x<w; ++x) {
        int dx=x-w/2, dy=y-h/2, r2=dx*dx+dy*dy;
        int v = 35+60*y/h;
        if (r2<h*h/7) v=230;
        if (r2<h*h/10) v=40;
        if (std::abs(dx)<w/7 && std::abs(dy)<h/22) v=230;
        auto noise=rng()%100;
        if (noise<6) v=noise<3 ? 0 : 255;
        std::fill_n(bgr.data()+3*(y*w+x),3,v);
    }
    return bgr;
}

void check(bool valid) {
    if (!valid) { std::cerr << "Output mismatch\n"; std::exit(1); }
}

void tests() {
    for (int bits=0; bits<512; ++bits) {
        Byte p[9];
        for (int i=0; i<9; ++i) p[i]=(bits>>i)&1;
        const int majority=std::accumulate(p,p+9,0)>=5;
        check(median9(p)==majority);
    }
    std::mt19937 gen(7);
    for (int w : {1,2,3,16,17,18,19,33,34,35,641}) {
        Buffer input(w*13*3);
        for (auto& v : input) v=gen()%256;
        Pipeline ref(w,13), candidate(w,13);
        ref.run(input,FullSort);
        for (auto method : {Network,Neon,Parallel}) {
            candidate.run(input,method);
            check(ref.gray==candidate.gray && ref.filtered==candidate.filtered
                  && ref.edges==candidate.edges);
        }
    }
    Pipeline known(5,5);
    known.run(Buffer(75,255),Parallel);
    check(known.gray[0]==255 && known.filtered[0]==0 && known.filtered[12]==255);
    check(known.edges[0]==0 && known.edges[6]==255 && known.edges[12]==0);
    std::cout << "512 binary windows and 11 widths passed. NEON=" << VISION_NEON << '\n';
}

int main(int argc, char** argv) {
    omp_set_dynamic(0);
    if (!std::getenv("OMP_NUM_THREADS")) omp_set_num_threads(4);
    if (argc==2 && std::string(argv[1])=="test") { tests(); return 0; }
    const int width=640, height=480;
    auto input=scene(width,height);
    Pipeline ref(width,height), p(width,height);
    ref.run(input,FullSort);
    if (argc==2 && std::string(argv[1])=="preview") {
        std::ofstream out("stages.pgm",std::ios::binary);
        out << "P5\n" << width*3 << ' ' << height << "\n255\n";
        for (int y=0; y<height; ++y)
            for (auto plane : {&ref.gray,&ref.filtered,&ref.edges})
                out.write(reinterpret_cast<const char*>(plane->data()+y*width),width);
        return out ? 0 : 1;
    }
    using Clock=std::chrono::steady_clock;
    const char* names[]={"sort","network","neon",VISION_NEON?"neon+omp":"network+omp"};
    std::cout << "640x480 | OpenMP thread limit " << omp_get_max_threads()
              << " | NEON=" << VISION_NEON << "\nmethod,median_ms,p95_ms\n";
    for (auto m : {FullSort,Network,Neon,Parallel}) {
        if (m==Neon && !VISION_NEON) continue;
        for (int i=0;i<5;++i) p.run(input,m);
        std::vector<double> samples;
        for (int i=0;i<101;++i) {
            auto start=Clock::now();
            p.run(input,m);
            samples.push_back(std::chrono::duration<double,std::milli>(Clock::now()-start).count());
            check(p.edges==ref.edges && p.filtered==ref.filtered && p.gray==ref.gray);
        }
        std::sort(samples.begin(),samples.end());
        std::cout << names[m] << ',' << samples[50] << ',' << samples[95] << '\n';
    }
}
