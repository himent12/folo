// Datasets: stats, images, boxes, and health check issues (docs/API.md, Datasets).
import type { Time } from './time';

/** Supported dataset format. */
export type DatasetFormat = 'yolo' | 'coco';
/** Dataset split name. */
export type Split = 'train' | 'val' | 'test';
/** Histogram with `edges.length === counts.length + 1`. */
export interface Histogram { edges: number[]; counts: number[]; }
/** Dataset box and label distribution statistics. */
export interface DatasetStats { boxes: number; empty_images: number; broken_labels: number; class_counts: number[]; box_size_hist: Histogram; boxes_per_image_hist: Histogram; }
/** Registered dataset record (`stats` and `revision` populated on `GET /api/datasets/{id}`). */
export interface Dataset { id: string; name: string; path: string; format: DatasetFormat; classes: string[]; created: Time; splits: Record<Split, number>; stats?: DatasetStats; revision?: string; }
/** `POST /api/datasets` body. */
export interface CreateDataset { name: string; path: string; format: 'auto' | DatasetFormat; }
/** `POST /api/datasets/synthetic` body. */
export interface CreateSyntheticDataset { name: string; images: number; classes: string[]; imgsz: number; seed: number; }
/** Pixel xyxy box in original image coordinates. */
export interface Box { class: number; x1: number; y1: number; x2: number; y2: number; }
/** Prediction box with class name and confidence score. */
export interface ScoredBox extends Box { name: string; score: number; }
/** Dataset image with ground-truth boxes. */
export interface DatasetImage { id: string; file: string; split: Split; width: number; height: number; boxes: Box[]; }
/** `GET /api/datasets/{id}/images` query. */
export interface DatasetImagesQuery { split?: Split; offset?: number; limit?: number; class?: number; }
/** Paginated dataset images response. */
export interface DatasetImages { total: number; images: DatasetImage[]; }
/** Finding category from `folo dataset check` (`GET /api/datasets/{id}/issues`). */
export type IssueKind = 'broken_label' | 'class_overflow' | 'out_of_range_box' | 'clipped_box' | 'zero_size_box' | 'duplicate_label' | 'corrupt_image' | 'missing_image' | 'duplicate_image' | 'empty_image' | 'other';
/** Issue severity level. */
export type IssueSeverity = 'error' | 'warning' | 'info';
/** Single dataset health finding. */
export interface DatasetIssue { kind: IssueKind; severity: IssueSeverity; file: string; line: number | null; message: string; fix?: string; }
/** `GET /api/datasets/{id}/issues` query. */
export interface DatasetIssuesQuery { kind?: IssueKind; severity?: IssueSeverity; offset?: number; limit?: number; }
/** Unfiltered issue totals by severity and kind. */
export interface IssueCounts { error: number; warning: number; info: number; by_kind: Partial<Record<IssueKind, number>>; }
/** Paginated dataset issues response. */
export interface DatasetIssues { total: number; issues: DatasetIssue[]; counts?: IssueCounts; }
