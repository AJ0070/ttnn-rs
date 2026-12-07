fn main() {
    eprintln!("CK main start");
    let dev = ttnn::Device::open(0).expect("open");
    eprintln!("CK device open");
    let t = ttnn::Tensor::from_f32(&dev, &vec![1.0f32; 32 * 32], &[32, 32], ttnn::DType::BF16, ttnn::Layout::Tile).expect("up");
    eprintln!("CK upload");
    let r = t.add_scalar(2.0).expect("add").to_vec_f32().expect("down");
    eprintln!("CK result {} {}", r[0], r[1023]);
}
