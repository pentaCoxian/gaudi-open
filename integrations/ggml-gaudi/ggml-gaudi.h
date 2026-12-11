#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef __cplusplus
extern "C" {
#endif

#define GGML_GAUDI_NAME "Gaudi"

GGML_BACKEND_API ggml_guid_t    ggml_backend_gaudi_guid(void);
GGML_BACKEND_API ggml_backend_t ggml_backend_gaudi_init(size_t dev_idx);

GGML_BACKEND_API bool ggml_backend_is_gaudi(ggml_backend_t backend);
GGML_BACKEND_API int  ggml_backend_gaudi_get_device_count(void);
GGML_BACKEND_API void ggml_backend_gaudi_get_device_description(int dev_idx, char * description, size_t description_size);
GGML_BACKEND_API void ggml_backend_gaudi_get_device_memory(int dev_idx, size_t * free, size_t * total);

GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_gaudi_buffer_type(size_t dev_num);
GGML_BACKEND_API ggml_backend_reg_t         ggml_backend_gaudi_reg(void);

#ifdef __cplusplus
}
#endif
