import os
import glob

# Mapeo de caracteres problemáticos a texto seguro (ASCII)
REPLACEMENTS = {
    # Acentos y Ñ
    'á': 'a', 'é': 'e', 'í': 'i', 'ó': 'o', 'ú': 'u',
    'Á': 'A', 'É': 'E', 'Í': 'I', 'Ó': 'O', 'Ú': 'U',
    'ñ': 'n', 'Ñ': 'N',
    # Emojis y Símbolos de Terminal
    '✅': '[OK]', '🚀': '[START]', '❌': '[ERROR]', 
    '⚠️': '[WARN]', '🎉': '[DONE]', '⏱': 'Time:',
    # Matemáticas y Griego
    'γ': 'gamma', 'φ': 'phi', 'ω': 'omega',
    '→': '->', '±': '+/-', '≤': '<=', '≥': '>=',
    '✓': '[OK]', '–': '-'
}

def sanitize_file(filepath):
    """Lee un archivo, reemplaza símbolos y lo sobrescribe."""
    try:
        # Leer como UTF-8
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()
        
        original_content = content
        
        # Aplicar reemplazos
        for bad, good in REPLACEMENTS.items():
            content = content.replace(bad, good)
            
        # Solo guardar si hubo cambios
        if content != original_content:
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(content)
            print(f" [FIXED] {filepath}")
        else:
            print(f" [CLEAN] {filepath}")
            
    except Exception as e:
        print(f" [ERROR] No se pudo leer {filepath}: {e}")

def main():
    print("Iniciando limpieza de caracteres para Windows...")
    
    # 1. Buscar en la carpeta 'scripts'
    script_files = glob.glob(os.path.join("scripts", "*.py"))
    
    # 2. Buscar en la carpeta raíz (por si run_all.py está ahí)
    root_files = glob.glob("*.py")
    
    all_files = script_files + root_files
    
    # Excluir este mismo script para no romperse a sí mismo
    this_script = os.path.basename(__file__)
    all_files = [f for f in all_files if this_script not in f]

    print(f"Procesando {len(all_files)} archivos...")
    for file in all_files:
        sanitize_file(file)
        
    print("\n¡Listo! Tus scripts ahora son compatibles con la terminal de Windows.")

if __name__ == "__main__":
    main()