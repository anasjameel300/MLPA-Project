import qrcode

def generate_qr(data, save_path=None):
    # Generate QR code and print to terminal
    qr = qrcode.QRCode()
    qr.add_data(data)
    qr.make()
    if save_path:
        img = qr.make_image(fill_color="black", back_color="white")
        img.save(save_path)
    try:
        qr.print_tty()
    except Exception:
        qr.print_ascii(invert=True)
    # Fallback: print QR matrix as text
    matrix = qr.get_matrix()
    for row in matrix:
        print("".join(["██" if cell else "  " for cell in row]))

if __name__ == "__main__":
    # Example details to encode
    details = (
        "Hemco Herbal medicine\n"
        "Since 1978\n"
        "Waris Colony Cross road no-6 Azadnagar\n"
        "Mango, Jamshedpur, Jharkhand\n"
        "A genuine product in E.H. World\n"
        "A genuine manufacture in E.H. World\n"
        "Contact: +91 9570193560"
    )
    generate_qr(details, save_path="hemco_qr.png")
