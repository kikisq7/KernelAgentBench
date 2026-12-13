#pragma once

// OpenCL host support shared by the Householder QR baseline and candidate.
// Matrices are row-major. The device holds the augmented matrix [A | I] with
// leading dimension ld = n + m, so element (i, j) is B[i * ld + j].

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef __APPLE__
#include <OpenCL/opencl.h>
#else
#include <CL/cl.h>
#endif

inline void cl_check(cl_int status, const char* operation) {
    if (status != CL_SUCCESS) {
        throw std::runtime_error(std::string(operation) + " failed: " + std::to_string(status));
    }
}

struct OpenCLState {
    cl_context context = nullptr;
    cl_device_id device = nullptr;
    cl_command_queue queue = nullptr;
    bool fp64 = true;

    static OpenCLState& instance() {
        static OpenCLState state;
        state.ensure();
        return state;
    }

    void ensure() {
        if (context != nullptr) {
            return;
        }
        // The scored device is a GPU with double precision. KAB_OPENCL_ALLOW_FP32_ONLY=1
        // is a development switch for a machine whose GPU has no fp64 (an Apple
        // GPU); the evaluator and the public test never set it.
        const char* relaxed = std::getenv("KAB_OPENCL_ALLOW_FP32_ONLY");
        const bool allow_fp32_only = relaxed != nullptr && std::string(relaxed) == "1";
        const cl_device_type type = CL_DEVICE_TYPE_GPU;
        cl_uint platforms_n = 0;
        cl_check(clGetPlatformIDs(0, nullptr, &platforms_n), "clGetPlatformIDs");
        if (platforms_n == 0) {
            throw std::runtime_error("no OpenCL platforms");
        }
        std::vector<cl_platform_id> platforms(platforms_n);
        cl_check(clGetPlatformIDs(platforms_n, platforms.data(), nullptr), "clGetPlatformIDs");
        for (cl_platform_id platform : platforms) {
            cl_uint devices_n = 0;
            if (clGetDeviceIDs(platform, type, 0, nullptr, &devices_n) != CL_SUCCESS || devices_n == 0) {
                continue;
            }
            std::vector<cl_device_id> devices(devices_n);
            cl_check(clGetDeviceIDs(platform, type, devices_n, devices.data(), nullptr), "clGetDeviceIDs");
            cl_device_fp_config fp64 = 0;
            clGetDeviceInfo(devices.front(), CL_DEVICE_DOUBLE_FP_CONFIG, sizeof(fp64), &fp64, nullptr);
            if (fp64 == 0 && !allow_fp32_only) {
                continue;
            }
            this->fp64 = fp64 != 0;
            device = devices.front();
            break;
        }
        if (device == nullptr) {
            throw std::runtime_error("no OpenCL GPU with double precision");
        }
        cl_int error = 0;
        context = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &error);
        cl_check(error, "clCreateContext");
        queue = clCreateCommandQueue(context, device, 0, &error);
        cl_check(error, "clCreateCommandQueue");
    }
};

// Move-only owner of an OpenCL handle.
template <typename Handle, cl_int (*Release)(Handle)>
class Owned {
public:
    Owned() = default;
    explicit Owned(Handle handle) : handle_(handle) {}
    Owned(const Owned&) = delete;
    Owned& operator=(const Owned&) = delete;
    Owned(Owned&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
    Owned& operator=(Owned&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }
    ~Owned() { reset(); }
    Handle get() const { return handle_; }
    Handle* address() { return &handle_; }

private:
    void reset() {
        if (handle_ != nullptr) {
            Release(handle_);
            handle_ = nullptr;
        }
    }
    Handle handle_ = nullptr;
};

using Buffer = Owned<cl_mem, clReleaseMemObject>;
using Kernel = Owned<cl_kernel, clReleaseKernel>;

inline cl_program build_program(const std::filesystem::path& path, const std::string& options) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("failed to read " + path.string());
    }
    std::ostringstream buffer;
    buffer << input.rdbuf();
    const std::string source = buffer.str();
    const char* text = source.c_str();
    const std::size_t length = source.size();
    cl_int error = 0;
    OpenCLState& state = OpenCLState::instance();
    cl_program program = clCreateProgramWithSource(state.context, 1, &text, &length, &error);
    cl_check(error, "clCreateProgramWithSource");
    error = clBuildProgram(program, 1, &state.device, options.c_str(), nullptr, nullptr);
    if (error != CL_SUCCESS) {
        std::size_t log_size = 0;
        clGetProgramBuildInfo(program, state.device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_size);
        std::vector<char> log(log_size + 1, '\0');
        clGetProgramBuildInfo(program, state.device, CL_PROGRAM_BUILD_LOG, log_size, log.data(), nullptr);
        clReleaseProgram(program);
        throw std::runtime_error(std::string("OpenCL build failed:\n") + log.data());
    }
    return program;
}

// One build per kernel file and option string. Building is not timed, but a
// build per matrix would make the evaluator slow.
inline cl_program cached_program(const std::filesystem::path& path, const std::string& options) {
    static std::map<std::string, cl_program> programs;
    const std::string key = path.string() + "|" + options;
    auto found = programs.find(key);
    if (found == programs.end()) {
        found = programs.emplace(key, build_program(path, options)).first;
    }
    return found->second;
}

inline Kernel make_kernel(cl_program program, const char* name) {
    cl_int error = 0;
    cl_kernel kernel = clCreateKernel(program, name, &error);
    cl_check(error, name);
    return Kernel(kernel);
}

// Largest power of two no bigger than `limit` and the kernel's work-group capacity.
inline std::size_t usable_work_group(cl_kernel kernel, std::size_t limit) {
    std::size_t capacity = 1;
    cl_check(
        clGetKernelWorkGroupInfo(
            kernel, OpenCLState::instance().device, CL_KERNEL_WORK_GROUP_SIZE, sizeof(capacity), &capacity, nullptr
        ),
        "CL_KERNEL_WORK_GROUP_SIZE"
    );
    std::size_t size = 1;
    while (size * 2 <= std::min(limit, capacity)) {
        size *= 2;
    }
    return size;
}

template <typename Real>
inline Buffer upload(const std::vector<Real>& host) {
    cl_int error = 0;
    cl_mem buffer = clCreateBuffer(
        OpenCLState::instance().context, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
        host.size() * sizeof(Real), const_cast<Real*>(host.data()), &error
    );
    cl_check(error, "clCreateBuffer");
    return Buffer(buffer);
}

template <typename Real>
inline Buffer allocate(std::size_t count) {
    cl_int error = 0;
    cl_mem buffer = clCreateBuffer(
        OpenCLState::instance().context, CL_MEM_READ_WRITE, count * sizeof(Real), nullptr, &error
    );
    cl_check(error, "clCreateBuffer");
    return Buffer(buffer);
}

template <typename Real>
inline std::vector<Real> download(const Buffer& buffer, std::size_t count) {
    std::vector<Real> host(count);
    cl_check(
        clEnqueueReadBuffer(
            OpenCLState::instance().queue, buffer.get(), CL_TRUE, 0, count * sizeof(Real), host.data(), 0, nullptr,
            nullptr
        ),
        "clEnqueueReadBuffer"
    );
    return host;
}

template <typename Value>
inline void set_arg(cl_kernel kernel, cl_uint index, const Value& value) {
    cl_check(clSetKernelArg(kernel, index, sizeof(Value), &value), "clSetKernelArg");
}

inline void set_arg(cl_kernel kernel, cl_uint index, const Buffer& buffer) {
    cl_mem handle = buffer.get();
    cl_check(clSetKernelArg(kernel, index, sizeof(cl_mem), &handle), "clSetKernelArg");
}

inline void launch(cl_kernel kernel, std::size_t global, std::size_t local) {
    cl_check(
        clEnqueueNDRangeKernel(OpenCLState::instance().queue, kernel, 1, nullptr, &global, &local, 0, nullptr, nullptr),
        "clEnqueueNDRangeKernel"
    );
}

inline void finish() { cl_check(clFinish(OpenCLState::instance().queue), "clFinish"); }

inline std::size_t round_up(std::size_t value, std::size_t multiple) {
    return ((value + multiple - 1) / multiple) * multiple;
}

template <typename Real>
inline const char* real_build_option();
template <>
inline const char* real_build_option<double>() { return ""; }
template <>
inline const char* real_build_option<float>() { return "-DQR_FLOAT"; }
