//! Standalone host-to-host benchmark. No Vulkan dependency in the ISP library.
use ash::{vk, Device, Entry};
use naga::{back::spv, front::wgsl, valid};
use std::time::Instant;

#[repr(C)]
struct Plane { data: *const u8, len: usize, stride: usize }
type Decode = unsafe extern "C" fn(*const Plane, usize, *mut u8, usize, usize, u32, u32) -> i32;

fn shader() -> Vec<u32> {
    let m = wgsl::parse_str(include_str!("rgb565.wgsl")).unwrap();
    let info = valid::Validator::new(valid::ValidationFlags::all(), valid::Capabilities::empty())
        .validate(&m).unwrap();
    spv::write_vec(&m, &info, &spv::Options::default(), None).unwrap()
}

struct Buffer {
    handle: vk::Buffer,
    memory: vk::DeviceMemory,
    mapped: *mut u8,
}

impl Buffer {
    unsafe fn new(dev: &Device, props: &vk::PhysicalDeviceMemoryProperties, size: usize) -> Self {
        let handle = dev.create_buffer(&vk::BufferCreateInfo::default()
            .size(size as u64).usage(vk::BufferUsageFlags::STORAGE_BUFFER), None).unwrap();
        let req = dev.get_buffer_memory_requirements(handle);
        let flags = vk::MemoryPropertyFlags::HOST_COHERENT | vk::MemoryPropertyFlags::HOST_VISIBLE;
        let index = (0..props.memory_type_count).filter(|&i| req.memory_type_bits & (1 << i) != 0
            && props.memory_types[i as usize].property_flags.contains(flags))
            .max_by_key(|&i| props.memory_types[i as usize].property_flags
                        .contains(vk::MemoryPropertyFlags::HOST_CACHED))
            .expect("requires coherent host-visible storage");
        let memory = dev.allocate_memory(&vk::MemoryAllocateInfo::default()
            .allocation_size(req.size).memory_type_index(index), None).unwrap();
        dev.bind_buffer_memory(handle, memory, 0).unwrap();
        let mapped = dev.map_memory(memory, 0, req.size, vk::MemoryMapFlags::empty()).unwrap().cast();
        Self { handle, memory, mapped }
    }

    unsafe fn destroy(self, dev: &Device) {
        dev.unmap_memory(self.memory);
        dev.destroy_buffer(self.handle, None);
        dev.free_memory(self.memory, None);
    }
}

unsafe fn run(decode: Decode, w: usize, h: usize) {
    let n = w * h;
    assert_eq!(n % 256, 0);
    let init = Instant::now();
    let entry = Entry::load().unwrap();
    let instance = entry.create_instance(&vk::InstanceCreateInfo::default(), None).unwrap();
    let (gpu, family) = instance.enumerate_physical_devices().unwrap().into_iter()
        .find_map(|p| instance.get_physical_device_queue_family_properties(p).iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE)).map(|i| (p, i as u32)))
        .expect("no Vulkan compute queue");
    let props = instance.get_physical_device_properties(gpu);
    println!("{:?} {w}x{h}", std::ffi::CStr::from_ptr(props.device_name.as_ptr()));
    let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&[1.])];
    let dev = instance.create_device(gpu, &vk::DeviceCreateInfo::default()
        .queue_create_infos(&queues), None).unwrap();
    let queue = dev.get_device_queue(family, 0);
    let memory = instance.get_physical_device_memory_properties(gpu);
    let input = Buffer::new(&dev, &memory, n*2);
    let output = Buffer::new(&dev, &memory, n*3);
    let storage = vk::DescriptorType::STORAGE_BUFFER;
    let bindings = [0, 1].map(|i| vk::DescriptorSetLayoutBinding::default().binding(i)
        .descriptor_type(storage).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE));
    let sets = [dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default()
        .bindings(&bindings), None).unwrap()];
    let layout = dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default()
        .set_layouts(&sets), None).unwrap();
    let module = dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&shader()), None).unwrap();
    let stage = vk::PipelineShaderStageCreateInfo::default().module(module)
        .stage(vk::ShaderStageFlags::COMPUTE).name(c"main");
    let pipeline = dev.create_compute_pipelines(vk::PipelineCache::null(),
        &[vk::ComputePipelineCreateInfo::default().layout(layout).stage(stage)], None).unwrap()[0];
    let sizes = [vk::DescriptorPoolSize::default().ty(storage).descriptor_count(2)];
    let pool = dev.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default()
        .max_sets(1).pool_sizes(&sizes), None).unwrap();
    let set = dev.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(pool).set_layouts(&sets)).unwrap();
    for (i, buf) in [input.handle, output.handle].iter().enumerate() {
        let info = [vk::DescriptorBufferInfo::default().buffer(*buf).range(vk::WHOLE_SIZE)];
        dev.update_descriptor_sets(&[vk::WriteDescriptorSet::default().dst_set(set[0])
            .dst_binding(i as u32).descriptor_type(storage).buffer_info(&info)], &[]);
    }
    let commands = dev.create_command_pool(&vk::CommandPoolCreateInfo::default()
        .queue_family_index(family), None).unwrap();
    let buffers = dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default()
        .command_pool(commands).command_buffer_count(1)).unwrap();
    let cmd = buffers[0];
    dev.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).unwrap();
    dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
    dev.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, layout, 0, &set, &[]);
    dev.cmd_dispatch(cmd, (n/256) as u32, 1, 1);
    let barrier = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE)
        .dst_access_mask(vk::AccessFlags::HOST_READ);
    dev.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::COMPUTE_SHADER,
        vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[barrier], &[], &[]);
    dev.end_command_buffer(cmd).unwrap();

    println!("Vulkan setup {:.3} ms", init.elapsed().as_secs_f64()*1000.);
    let mut src: Vec<u8> = (0..n).flat_map(|i| (i as u16).wrapping_mul(40503).to_le_bytes()).collect();
    let mut cpu = vec![0u8; n*3];
    let mut result = vec![0u8; n*3];
    let mut samples = [Vec::new(), Vec::new()];
    for iter in 0..24 {
        src[0] = iter as u8;
        let plane = Plane { data: src.as_ptr(), len: src.len(), stride: 2*w };
        for k in [iter%2, 1-iter%2] {
            let start = Instant::now();
            if k == 0 {
                assert_eq!(decode(&plane, 1, cpu.as_mut_ptr(), w, h, 6, 0), 0);
            } else {
                std::ptr::copy_nonoverlapping(src.as_ptr(), input.mapped, src.len());
                dev.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&buffers)],
                                 vk::Fence::null()).unwrap();
                dev.queue_wait_idle(queue).unwrap();
                std::ptr::copy_nonoverlapping(output.mapped, result.as_mut_ptr(), result.len());
            }
            if iter >= 3 { samples[k].push(start.elapsed().as_secs_f64()*1000.); }
        }
        assert!(cpu == result, "GPU output differs from mars_isp");
    }
    for (name, mut times) in ["CPU", "Vulkan"].into_iter().zip(samples) {
        times.sort_by(f64::total_cmp);
        println!("{name} median {:.3} ms, p95 {:.3} ms", times[10], times[19]);
    }
    dev.destroy_command_pool(commands, None);
    dev.destroy_descriptor_pool(pool, None);
    dev.destroy_pipeline(pipeline, None);
    dev.destroy_shader_module(module, None);
    dev.destroy_pipeline_layout(layout, None);
    dev.destroy_descriptor_set_layout(sets[0], None);
    input.destroy(&dev);
    output.destroy(&dev);
    dev.destroy_device(None);
    instance.destroy_instance(None);
    drop(entry);
}

fn main() {
    let path = std::env::args_os().nth(1).expect("pass path to release ISP library");
    unsafe {
        let lib = libloading::Library::new(path).unwrap();
        let decode = lib.get::<Decode>(b"mars_isp_camera_rgb_v1").unwrap();
        for (w, h) in [(640, 480), (1920, 1080), (3840, 2160)] { run(*decode, w, h); }
    }
}
