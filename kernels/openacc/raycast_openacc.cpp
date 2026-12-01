// Independent OpenACC implementation of RayPort's dense and brick ray marcher.
// Volume I/O and occupancy preprocessing are shared; the ray loop is not.
#include <openacc.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include "../common/volume.hpp"

using namespace rayport;

#pragma acc routine seq
static int clamp_index(int x, int hi) { return x < 0 ? 0 : (x > hi ? hi : x); }

#pragma acc routine seq
static float sample_voxel(const uint8_t* data, int n, int x, int y, int z) {
    x = clamp_index(x, n - 1); y = clamp_index(y, n - 1); z = clamp_index(z, n - 1);
    return static_cast<float>(data[(static_cast<size_t>(z) * n + y) * n + x]);
}

#pragma acc routine seq
static float lerp_value(float a, float b, float t) { return a + (b - a) * t; }

#pragma acc routine seq
static float trilinear(const uint8_t* data, int n, float x, float y, float z) {
    const float fx = x * n - 0.5f, fy = y * n - 0.5f, fz = z * n - 0.5f;
    const int ix = static_cast<int>(floorf(fx));
    const int iy = static_cast<int>(floorf(fy));
    const int iz = static_cast<int>(floorf(fz));
    const float tx = fx - ix, ty = fy - iy, tz = fz - iz;
    const float a = lerp_value(sample_voxel(data,n,ix,iy,iz), sample_voxel(data,n,ix+1,iy,iz), tx);
    const float b = lerp_value(sample_voxel(data,n,ix,iy+1,iz), sample_voxel(data,n,ix+1,iy+1,iz), tx);
    const float c = lerp_value(sample_voxel(data,n,ix,iy,iz+1), sample_voxel(data,n,ix+1,iy,iz+1), tx);
    const float d = lerp_value(sample_voxel(data,n,ix,iy+1,iz+1), sample_voxel(data,n,ix+1,iy+1,iz+1), tx);
    return lerp_value(lerp_value(a,b,ty), lerp_value(c,d,ty), tz);
}

#pragma acc routine seq
static bool intersect_axis(float origin, float direction, float lo, float hi,
                           float& near_t, float& far_t) {
    if (fabsf(direction) < 1e-12f) return origin >= lo && origin <= hi;
    float a = (lo - origin) / direction, b = (hi - origin) / direction;
    if (a > b) { float t = a; a = b; b = t; }
    if (a > near_t) near_t = a;
    if (b < far_t) far_t = b;
    return near_t <= far_t;
}

#pragma acc routine seq
static bool box_intersection(float ox, float oy, float oz, float dx, float dy, float dz,
                             float lx, float ly, float lz, float hx, float hy, float hz,
                             float& t0, float& t1) {
    float a = -1e30f, b = 1e30f;
    if (!intersect_axis(ox,dx,lx,hx,a,b) || !intersect_axis(oy,dy,ly,hy,a,b) ||
        !intersect_axis(oz,dz,lz,hz,a,b)) return false;
    t0 = a; t1 = b;
    return true;
}

struct View { float ox,oy,oz, fx,fy,fz, rx,ry,rz, ux,uy,uz, tan_half, aspect; };

// Each invocation owns one pixel and its local accumulation state.
#pragma acc routine seq
static int render_pixel(const uint8_t* data, const uint8_t* bricks, const float* tf,
                        int n, int brick, int nb, int mode, int x, int y,
                        int width, int height, float dt, View v, uint8_t* output) {
    const float nx = (2.f * (static_cast<float>(x) + 0.5f) / width - 1.f) * v.aspect * v.tan_half;
    const float ny = (1.f - 2.f * (static_cast<float>(y) + 0.5f) / height) * v.tan_half;
    float dx = v.fx + v.rx*nx + v.ux*ny, dy = v.fy + v.ry*nx + v.uy*ny, dz = v.fz + v.rz*nx + v.uz*ny;
    const float len = sqrtf(dx*dx + dy*dy + dz*dz);
    dx /= len; dy /= len; dz /= len;
    float near_t, far_t;
    const size_t offset = (static_cast<size_t>(y) * width + x) * 3;
    if (!box_intersection(v.ox,v.oy,v.oz,dx,dy,dz,0.f,0.f,0.f,1.f,1.f,1.f,near_t,far_t)) {
        output[offset]=output[offset+1]=output[offset+2]=0; return 0;
    }
    if (near_t < 0.f) near_t = 0.f;
    float t=near_t, transmittance=1.f, red=0.f, green=0.f, blue=0.f;
    const float cell_width = static_cast<float>(brick) / n;
    int steps=0, lookups=0;
    // RP_KERNEL_BEGIN
    while (t < far_t && transmittance > 1e-3f && steps < 8192) {
        const float px=v.ox+dx*t, py=v.oy+dy*t, pz=v.oz+dz*t;
        if (mode == 1) {
            const int bx=clamp_index(static_cast<int>(px*n)/brick,nb-1);
            const int by=clamp_index(static_cast<int>(py*n)/brick,nb-1);
            const int bz=clamp_index(static_cast<int>(pz*n)/brick,nb-1);
            if (bricks[(static_cast<size_t>(bz)*nb+by)*nb+bx] == 0) {
                float entry, exit;
                const float lx=bx*cell_width, ly=by*cell_width, lz=bz*cell_width;
                if (box_intersection(v.ox,v.oy,v.oz,dx,dy,dz,lx,ly,lz,
                                     lx+cell_width,ly+cell_width,lz+cell_width,entry,exit)) {
                    float k=floorf((exit-near_t)/dt)+1.f;
                    if (k < 1.f) k=1.f;
                    const float next=near_t+k*dt;
                    t=next > t ? next : t+dt;
                    ++steps; continue;
                }
            }
        }
        const float intensity=trilinear(data,n,px,py,pz);
        ++lookups;
        const int ti=clamp_index(static_cast<int>(intensity*255.f+0.5f),255);
        const float alpha=tf[ti*4+3];
        if (alpha > 0.f) {
            red += transmittance*alpha*tf[ti*4];
            green += transmittance*alpha*tf[ti*4+1];
            blue += transmittance*alpha*tf[ti*4+2];
            transmittance *= (1.f-alpha);
        }
        t += dt; ++steps;
    }
    // RP_KERNEL_END
    output[offset] = static_cast<uint8_t>((red < 0.f ? 0.f : (red > 1.f ? 1.f : red))*255.f+0.5f);
    output[offset+1] = static_cast<uint8_t>((green < 0.f ? 0.f : (green > 1.f ? 1.f : green))*255.f+0.5f);
    output[offset+2] = static_cast<uint8_t>((blue < 0.f ? 0.f : (blue > 1.f ? 1.f : blue))*255.f+0.5f);
    return lookups;
}

static View make_view(int width, int height, float yaw, float pitch, float distance, float fov) {
    const float cy=std::cos(pitch*3.14159265f/180.f), sy=std::sin(pitch*3.14159265f/180.f);
    const float yr=yaw*3.14159265f/180.f;
    View v{};
    v.ox=0.5f+std::sin(yr)*cy*distance; v.oy=0.5f+sy*distance; v.oz=0.5f+std::cos(yr)*cy*distance;
    v.fx=0.5f-v.ox; v.fy=0.5f-v.oy; v.fz=0.5f-v.oz;
    const float fl=std::sqrt(v.fx*v.fx+v.fy*v.fy+v.fz*v.fz); v.fx/=fl; v.fy/=fl; v.fz/=fl;
    v.rx=-v.fz; v.ry=0.f; v.rz=v.fx;
    const float rl=std::sqrt(v.rx*v.rx+v.ry*v.ry+v.rz*v.rz); v.rx/=rl; v.ry/=rl; v.rz/=rl;
    v.ux=v.ry*v.fz-v.rz*v.fy; v.uy=v.rz*v.fx-v.rx*v.fz; v.uz=v.rx*v.fy-v.ry*v.fx;
    v.tan_half=std::tan(fov*0.5f*3.14159265358979f/180.f); v.aspect=static_cast<float>(width)/height;
    return v;
}

int main(int argc, char** argv) {
    std::string volume_path, output_path="openacc.ppm", mode_name="dense";
    int width=512,height=512,samples=512,brick=8,dilate=0,reps=1,warmup=0;
    float yaw=0.f,pitch=20.f,distance=3.f,fov=45.f;
    for (int i=1;i<argc;++i) {
        const std::string arg=argv[i];
        if (i+1>=argc) { std::fprintf(stderr,"missing value for %s\n",arg.c_str()); return 2; }
        const char* value=argv[++i];
        if (arg=="--volume") volume_path=value;
        else if (arg=="--out") output_path=value;
        else if (arg=="--ess") mode_name=value;
        else if (arg=="--width") width=std::atoi(value);
        else if (arg=="--height") height=std::atoi(value);
        else if (arg=="--samples") samples=std::atoi(value);
        else if (arg=="--brick") brick=std::atoi(value);
        else if (arg=="--brick-dilate") dilate=std::atoi(value);
        else if (arg=="--reps") reps=std::atoi(value);
        else if (arg=="--warmup") warmup=std::atoi(value);
        else if (arg=="--yaw") yaw=std::atof(value);
        else if (arg=="--pitch") pitch=std::atof(value);
        else if (arg=="--dist") distance=std::atof(value);
        else if (arg=="--fov") fov=std::atof(value);
        else { std::fprintf(stderr,"unknown option: %s\n",arg.c_str()); return 2; }
    }
    if (volume_path.empty() || width<1 || height<1 || samples<1 || brick<1 || reps<1 || warmup<0 ||
        (mode_name!="dense" && mode_name!="brick")) {
        std::fprintf(stderr,"require --volume and valid dimensions; --ess supports dense|brick\n"); return 2;
    }
    Volume volume; std::string error;
    if (!loadVolume(volume_path,volume,error)) { std::fprintf(stderr,"%s\n",error.c_str()); return 1; }
    volume.buildBricks(brick,dilate);
    const int n=volume.n, nb=volume.nb, mode=mode_name=="brick" ? 1 : 0;
    const size_t voxel_count=volume.data.size(), brick_count=volume.brickMax.size(), output_count=static_cast<size_t>(width)*height*3;
    const uint8_t* data=volume.data.data(); const uint8_t* bricks=volume.brickMax.data();
    float tf_storage[kTFSize*4]; makeGrayscaleTF(tf_storage); const float* tf=tf_storage;
    std::vector<uint8_t> rgb(output_count); uint8_t* output=rgb.data();
    const View view=make_view(width,height,yaw,pitch,distance,fov);
    const float dt=1.f/static_cast<float>(samples);
    std::vector<double> times; unsigned long long lookups=0;
    const acc_device_t selected=acc_get_device_type();
    const char* device_kind=selected==acc_device_host ? "host" : (selected==acc_device_nvidia ? "nvidia" : "other");
    #pragma acc data copyin(data[0:voxel_count],bricks[0:brick_count],tf[0:1024]) copyout(output[0:output_count])
    {
        for (int rep=-warmup;rep<reps;++rep) {
            lookups=0; const auto t0=std::chrono::steady_clock::now();
            #pragma acc parallel loop collapse(2) present(data[0:voxel_count],bricks[0:brick_count],tf[0:1024],output[0:output_count]) reduction(+:lookups)
            for (int y=0;y<height;++y) for (int x=0;x<width;++x)
                lookups+=static_cast<unsigned long long>(render_pixel(data,bricks,tf,n,brick,nb,mode,x,y,width,height,dt,view,output));
            #pragma acc wait
            const auto t1=std::chrono::steady_clock::now();
            if (rep>=0) times.push_back(std::chrono::duration<double,std::milli>(t1-t0).count());
        }
    }
    if (!writePPM(output_path,rgb,width,height)) { std::fprintf(stderr,"cannot write output\n"); return 1; }
    std::vector<double> sorted=times; std::sort(sorted.begin(),sorted.end());
    std::string all; char buffer[48];
    for (size_t i=0;i<times.size();++i) { std::snprintf(buffer,sizeof(buffer),"%s%.6f",i?",":"",times[i]); all+=buffer; }
    std::printf("{\"backend\":\"openacc\",\"device_kind\":\"%s\",\"ess\":\"%s\",\"n\":%d,\"width\":%d,\"height\":%d,\"samples\":%d,\"brick\":%d,\"dilate\":%d,\"warmup\":%d,\"reps\":%d,\"ms\":%.6f,\"ms_all\":[%s],\"lookups\":%llu,\"out\":\"%s\"}\n",
        device_kind,mode_name.c_str(),n,width,height,samples,brick,dilate,warmup,reps,sorted[sorted.size()/2],all.c_str(),lookups,jsonEscape(output_path).c_str());
    return 0;
}
