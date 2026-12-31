// DeepStream bounding box parser for FOLO models exported with decoded outputs.
//
// The model has one output, `detections`, in one of two layouts (one row per box, corners in network input pixels):
//   [anchors, 4 + classes]  x1 y1 x2 y2, then one score per class. nvinfer runs NMS on what this returns.
//   [boxes, 6]              x1 y1 x2 y2 score class, already final (a model with an NMS-free one-to-one head).
// nvinfer scales the boxes back to the frame. FOLO_END_TO_END, set by the Makefile, picks the layout.

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <vector>

#include "nvdsinfer_custom_impl.h"

#ifndef FOLO_END_TO_END
#define FOLO_END_TO_END 0
#endif

extern "C" bool NvDsInferParseFolo(std::vector<NvDsInferLayerInfo> const &outputLayersInfo,
                                   NvDsInferNetworkInfo const &networkInfo,
                                   NvDsInferParseDetectionParams const &detectionParams,
                                   std::vector<NvDsInferObjectDetectionInfo> &objectList) {
    const NvDsInferLayerInfo *layer = nullptr;
    for (const auto &candidate : outputLayersInfo) {
        if (candidate.layerName != nullptr && std::strcmp(candidate.layerName, "detections") == 0) layer = &candidate;
    }
    if (layer == nullptr || layer->buffer == nullptr || layer->inferDims.numDims < 2) {
        std::cerr << "FOLO parser: the model has no `detections` output" << std::endl;
        return false;
    }
    if (layer->dataType != FLOAT) {
        std::cerr << "FOLO parser: `detections` must be FP32" << std::endl;
        return false;
    }

    // The batch dimension is not part of inferDims.
    const unsigned int rows = layer->inferDims.d[layer->inferDims.numDims - 2];
    const unsigned int columns = layer->inferDims.d[layer->inferDims.numDims - 1];
    const auto &thresholds = detectionParams.perClassPreclusterThreshold;
    if (columns < (FOLO_END_TO_END ? 6u : 5u)) {
        std::cerr << "FOLO parser: `detections` has " << columns << " values per box" << std::endl;
        return false;
    }

    const float *row = static_cast<const float *>(layer->buffer);
    const float width = static_cast<float>(networkInfo.width), height = static_cast<float>(networkInfo.height);
    for (unsigned int i = 0; i < rows; ++i, row += columns) {
        unsigned int best = 0;
        float score = row[4];
        if (FOLO_END_TO_END) {
            // Also false for NaN. A float past the class count may not fit an integer.
            if (!(row[5] >= 0.0f && row[5] < static_cast<float>(detectionParams.numClassesConfigured))) continue;
            best = static_cast<unsigned int>(row[5] + 0.5f);
        } else {
            for (unsigned int c = 1; c < columns - 4; ++c) {
                if (row[4 + c] > score) {
                    score = row[4 + c];
                    best = c;
                }
            }
        }
        if (best >= detectionParams.numClassesConfigured || best >= thresholds.size()) continue;
        if (!(score >= thresholds[best])) continue;

        if (!std::isfinite(row[0]) || !std::isfinite(row[1]) || !std::isfinite(row[2]) || !std::isfinite(row[3])) continue;
        const float x1 = std::min(std::max(row[0], 0.0f), width), y1 = std::min(std::max(row[1], 0.0f), height);
        const float x2 = std::min(std::max(row[2], 0.0f), width), y2 = std::min(std::max(row[3], 0.0f), height);
        if (x2 - x1 < 1.0f || y2 - y1 < 1.0f) continue;

        NvDsInferObjectDetectionInfo object{};
        object.classId = best;
        object.left = x1;
        object.top = y1;
        object.width = x2 - x1;
        object.height = y2 - y1;
        object.detectionConfidence = std::min(score, 1.0f);
        objectList.push_back(object);
    }
    return true;
}

CHECK_CUSTOM_PARSE_FUNC_PROTOTYPE(NvDsInferParseFolo);
