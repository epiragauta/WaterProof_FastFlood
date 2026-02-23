# Sistema de Logging - WaterProof FastFlood

## Descripción

Sistema de logging implementado en `Adapter_FastFlood.py` para hacer seguimiento detallado de operaciones y uso de memoria durante la ejecución del modelo FastFlood.

## Características

### 1. Logger Configurado

- **Formato detallado**: Timestamp, nivel, función, línea y mensaje
- **Dual output**: Consola (stdout) y archivo de log
- **Nivel configurable**: INFO por defecto (DEBUG disponible para más detalle)

### 2. Tracking de Memoria

Utiliza `psutil` para monitorear el uso de memoria del proceso:

- **RSS (Resident Set Size)**: Memoria física real en uso
- **VMS (Virtual Memory Size)**: Memoria virtual total
- **Porcentaje**: % de RAM del sistema en uso

### 3. Funciones Helper

| Función | Propósito |
|---------|-----------|
| `setup_logger(name, log_file, level)` | Configura un logger con handlers de consola y archivo |
| `get_memory_usage()` | Obtiene uso actual de memoria del proceso |
| `log_memory(logger, message, level)` | Log con información de memoria actual |
| `log_array_info(logger, array, name)` | Log con info detallada de arrays numpy |
| `get_module_logger(log_file)` | Obtiene/crea el logger global del módulo |

## Puntos de Logging Implementados

### En `Raster2DataFrame_Damages` (función crítica de memoria)

```
Línea aprox | Evento | Información logueada
----------- | ------ | --------------------
~1990       | Inicio función | Parámetros y memoria inicial
~2000       | Lectura cobertura | Tamaño del array cov_data + RAM
~2010       | Máscara espacial | Tamaño de mascara_geo + RAM
~2020       | Filtro códigos | **CRÍTICO**: np.isin, mascaras, np.where + RAM
~2040       | DataFrame base | Tamaño del DataFrame inicial + RAM
~2050-2090  | Loop rasters | **CRÍTICO**: Por cada raster de profundidad:
            |                | - Antes/después de abrir
            |                | - Antes/después de WarpedVRT
            |                | - Antes/después de read(1)
            |                | - Tamaño de prof_data
            |                | - Después de agregar al DataFrame
            |                | - Después de liberar memoria (del)
~2100       | Threshold | Antes/después de aplicar threshold
~2110       | Filtro final | Antes/después de eliminar filas vacías
~2120       | Retorno | Memoria final antes de retornar
```

### En `BashFastFlood`

```
Línea aprox | Evento | Información logueada
----------- | ------ | --------------------
~3435       | Inicio función | Parámetros del JSON y memoria inicial
~3775       | Por escenario | Antes/después de Raster2DataFrame_Damages
```

## Formato de Logs

### Ejemplo de salida:

```
[2026-02-20 02:45:12] INFO     [Raster2DataFrame_Damages:1990] ================================================================================
[2026-02-20 02:45:12] INFO     [Raster2DataFrame_Damages:1991] INICIANDO Raster2DataFrame_Damages
[2026-02-20 02:45:12] INFO     [log_memory:183] Memoria inicial [RAM: 156.2 MB | 1.0%]
[2026-02-20 02:45:12] INFO     [Raster2DataFrame_Damages:2000] Raster de cobertura: /app/outputs/.../GHS_BUILT_C.tif
[2026-02-20 02:45:13] INFO     [Raster2DataFrame_Damages:2010] Leyendo raster de cobertura...
[2026-02-20 02:45:13] INFO     [log_memory:183] Antes de leer cobertura [RAM: 156.4 MB | 1.0%]
[2026-02-20 02:45:15] DEBUG    [log_array_info:195] cov_data: shape=(12500, 15000), dtype=uint8, size=178.81 MB
[2026-02-20 02:45:15] INFO     [log_memory:183] Después de cargar cobertura [RAM: 335.6 MB | 2.1%]
...
[2026-02-20 02:45:20] INFO     [Raster2DataFrame_Damages:2020] Aplicando filtro por codigos de cobertura: [50]
[2026-02-20 02:45:20] INFO     [log_memory:183] ANTES de crear mascara_cod (np.isin) [RAM: 335.8 MB | 2.1%]
[2026-02-20 02:45:22] DEBUG    [log_array_info:195] mascara_cod: shape=(12500, 15000), dtype=bool, size=178.81 MB
[2026-02-20 02:45:22] INFO     [log_memory:183] DESPUES de crear mascara_cod [RAM: 514.9 MB | 3.3%]
...
[2026-02-20 02:46:30] INFO     [Raster2DataFrame_Damages:2050] [1/10] Procesando raster: TR_1000
[2026-02-20 02:46:30] INFO     [log_memory:183] ANTES de abrir raster 1 [RAM: 520.3 MB | 3.3%]
[2026-02-20 02:46:35] INFO     [log_memory:183] ANTES de vrt_prof.read(1) - Raster 1 [RAM: 525.1 MB | 3.4%]
[2026-02-20 02:46:50] DEBUG    [log_array_info:195] prof_data[TR_1000]: shape=(12500, 15000), dtype=float32, size=715.26 MB
[2026-02-20 02:46:50] INFO     [log_memory:183] DESPUES de leer prof_data - Raster 1 [RAM: 1240.8 MB | 7.9%]  ← PICO
...
```

## Ubicación de Archivos de Log

Los logs se escriben en dos lugares:

1. **Consola (stdout)**: Visible en los logs de Docker
   ```bash
   docker logs -f waterproof-adapter-fastflood_worker_1
   ```

2. **Archivo**: `{ProjectPath}/{NameBasinFolder}/log_FastFlood.txt`
   - Ejemplo: `/app/outputs/fastflood/1017_564_2026-2-19/log_FastFlood.txt`
   - Mismo archivo que ya usaba FastFlood
   - Formato append (no sobrescribe)

## Uso en Desarrollo

### Activar modo DEBUG para más detalle:

En `BashFastFlood`, después de crear el logger:

```python
logger = get_module_logger(log_file=log_file)
logger.setLevel(logging.DEBUG)  # ← Agregar esta línea
```

### Agregar logging en nuevas funciones:

```python
def mi_funcion_nueva(param1, param2, log_file=None):
    logger = get_module_logger(log_file=log_file)

    logger.info("Iniciando mi_funcion_nueva")
    log_memory(logger, "Estado inicial")

    # Operación crítica
    logger.info("Realizando operacion critica...")
    resultado = operacion_pesada()
    log_memory(logger, "Despues de operacion")

    logger.info(f"Completado: {len(resultado)} items procesados")
    return resultado
```

## Análisis de Logs para Debugging de OOM

### Buscar picos de memoria:

```bash
# Extraer solo las líneas con memoria
docker logs waterproof-adapter-fastflood_worker_1 2>&1 | grep "RAM:"

# Ordenar por uso de RAM (campo después de "RAM:")
docker logs waterproof-adapter-fastflood_worker_1 2>&1 | grep "RAM:" | \
  awk -F'RAM: ' '{print $2}' | sort -n
```

### Identificar operación que causa OOM:

Buscar el último log antes del SIGKILL:

```bash
docker logs waterproof-adapter-fastflood_worker_1 2>&1 | \
  grep -B 5 "signal 9"
```

El último log con timestamp te dirá exactamente qué operación estaba ejecutando cuando murió el proceso.

### Ejemplo de análisis:

```
[2026-02-20 02:46:50] INFO [RAM: 1240.8 MB | 7.9%]
[2026-02-20 02:47:15] INFO [RAM: 2560.3 MB | 16.4%]
[2026-02-20 02:47:40] INFO [RAM: 5120.6 MB | 32.8%]
[2026-02-20 02:48:05] INFO [RAM: 10240.2 MB | 65.5%]
[2026-02-20 02:48:30] INFO [RAM: 12800.5 MB | 81.9%]  ← Último log
worker_1 | [2026-02-20 02:48:35] Process exited with signal 9
```

→ El proceso murió justo después de alcanzar 12.8 GB (cerca del límite de 14 GB si estaba configurado)

## Diagnóstico de la Línea 1973 (ahora ~2020)

La línea que mostraba `"Aplicando filtro por códigos de cobertura"` ahora tiene logging detallado:

```python
# ANTES: Solo print
print(f"Aplicando filtro por códigos de cobertura: {codigos_cobertura}")
mascara_cod = np.isin(cov_data, codigos_cobertura)

# AHORA: Logging antes y después
logger.info(f"Aplicando filtro por codigos de cobertura: {codigos_cobertura}")
log_memory(logger, "ANTES de crear mascara_cod (np.isin)")

mascara_cod = np.isin(cov_data, codigos_cobertura)

log_array_info(logger, mascara_cod, "mascara_cod")
log_memory(logger, "DESPUES de crear mascara_cod")
```

Esto permite identificar si `np.isin()` está consumiendo memoria excesiva.

## Recomendaciones

### Para producción:
- Mantener nivel INFO
- Revisar logs periódicamente para detectar tendencias

### Para debugging de OOM:
- Activar nivel DEBUG
- Analizar los últimos logs antes del SIGKILL
- Comparar picos de memoria entre ejecuciones exitosas y fallidas

### Para optimización:
- Identificar operaciones que causan saltos grandes de RAM
- Priorizar optimización de las 3-5 operaciones con mayor incremento

---

**Autor:** Claude Code
**Fecha:** 2026-02-20
**Versión:** 1.0
**Archivo:** `app/WaterProof_FastFlood/Adapter_FastFlood.py`
