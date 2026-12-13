# Настройки mars-isp

Инвентаризация экспортов `mars_isp`, `ops`, `cv`, `isp`, `stitch` и `io`. В таблице ниже 182 функции под 348 именами. Повторные экспорты объединены по объекту функции. Проверить текущий состав можно через `mars.Config.operations()`. Метод возвращает имена и полные сигнатуры.

## Где менять параметры

| Участок | Доступно | Что остаётся внутри реализации |
| --- | --- | --- |
| Bayer и цвет | `cfg.isp`, радиусы Bayer NR и резкости, порядок шагов, экспозиция, AWB, CCM, тон, подавление шума, резкость | Размеры ядер демозаики и медианного фильтра 3×3, коэффициенты интерполяции, минимальная яркость выборки AWB |
| Геометрия и оптика | `cfg.configure("isp.build_borehole_unwrap_maps", ...)`, `resize`, `remap`, `rotate` | Карты, исходные изображения и буферы передаются при вызове |
| Сшивка | `cfg.stitch`, масштаб, число уровней, размер грубого уровня, поиск, фаза, поворот, дрейф и замыкание | Пирамида останавливается при короткой стороне меньше 48 или если перекрытие следующего уровня меньше 6. Для масштаба кроме 0.5 минимальная новая сторона равна 16. Для поворота остаётся ограничение смещения 0.42 размера блока |
| Контроль качества | `cfg.quality`, пороги, глубина поиска повторов, режим отчёта и фильтрации | Яркость и доли пикселей считаются без внешней рамки шириной один пиксель |
| Потоки | `cfg.runtime`, лимит потоков, полосы и память двух фильтров, размер блока для плоских массивов, выбор AVX2, буферы и таймеры | Пороги распараллеливания отдельных ядер, NEON, оптимизации компилятора и FFT |
| Захват и классы | Методы объектов камер, потоков и накопителей вызываются напрямую | Управление устройствами, дескрипторы, обратные вызовы и время жизни памяти не входят в профиль |

## Диапазоны

Значения по умолчанию соответствуют `balanced`. Прочерк означает отсутствие отдельной границы в схеме. Дополнительные ограничения зависят от размеров кадра и формата. Взаимные ограничения проверяются через `cfg.validate()`, при сохранении, загрузке и запуске.

| Параметр | По умолчанию | Мин. | Макс. | Варианты или число элементов |
| --- | --- | --- | --- | --- |
| `runtime.threads` | `0` | 0 | 1024 | — |
| `runtime.legacy_malvar` | `False` | — | — | Прежние веса SIMD для Malvar 5×5 при True. Требуется тот же SIMD-бэкенд. |
| `runtime.simd` | `auto` | — | — | auto, scalar |
| `runtime.tile_size` | `0` | 0 | 1048576 | — |
| `runtime.memory_limit_mb` | `0` | 0 | 1048576 | — |
| `runtime.block_size` | `4096` | 64 | 1048576 | — |
| `runtime.reuse_buffers` | `False` | — | — | — |
| `runtime.timings` | `False` | — | — | — |
| `runtime.fuse_color` | `True` | — | — | — |
| `runtime.fuse_demosaic` | `True` | — | — | — |
| `runtime.inplace_post` | `True` | — | — | — |
| `isp.pattern` | `RGGB` | — | — | RGGB, GRBG, GBRG, BGGR |
| `isp.white_level` | `1023.0` | 1 | 65535 | — |
| `isp.raw_steps` | `('dpc',)` | — | — | hotpix, dpc, bayer_nr, lsc_mesh, black_level |
| `isp.post_steps` | `('chroma_nr', 'defringe')` | — | — | chroma_nr, defringe, sharpen_y, mask_ring, flip |
| `isp.raw_only` | `False` | — | — | — |
| `isp.demosaic` | `malvar5x5` | — | — | ea, malvar5x5, rcd, ahd |
| `isp.hotpix_sigma` | `6.0` | 0 | — | — |
| `isp.dpc_abs_thr` | `12.0` | 0 | — | — |
| `isp.dpc_rel_thr` | `0.3` | 0 | — | — |
| `isp.denoise.strength` | `1.0` | 0 | — | — |
| `isp.denoise.radius` | `2` | 1 | 8 | — |
| `isp.black_level_pct` | `0.0` | 0 | 100 | — |
| `isp.awb.enabled` | `True` | — | — | — |
| `isp.awb.gains` | `None` | 0 | — | 3 |
| `isp.awb.ring` | `(0.32, 0.78)` | 0 | — | 2 |
| `isp.awb.chroma_max` | `0.22` | 1e-08 | — | — |
| `isp.awb.target_med` | `0.16` | 1e-08 | 1 | — |
| `isp.awb.floor` | `0.02` | 0 | 1 | — |
| `isp.awb.ceil` | `0.9` | 0 | 1 | — |
| `isp.awb.gain_min` | `0.01` | 1e-08 | — | — |
| `isp.awb.gain_max` | `4.0` | 0 | — | — |
| `isp.awb.luma_floor` | `0.004` | 0 | 1 | — |
| `isp.awb.target_samples` | `80000` | 1000 | 2147483647 | — |
| `isp.ccm` | `(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)` | — | — | 9 |
| `isp.use_ccm` | `True` | — | — | — |
| `isp.highlight_threshold` | `0.7` | 0 | 1 | — |
| `isp.do_neutralize_clipped` | `False` | — | — | — |
| `isp.green_clip_frac` | `0.98` | 0 | 1 | — |
| `isp.exposure_ev` | `0.0` | -149 | 127 | — |
| `isp.lift` | `None` | 0 | — | — |
| `isp.lift_max` | `3.5` | 1 | — | — |
| `isp.lift_deadband` | `1.05` | 1 | — | — |
| `isp.gamma` | `1.0` | 1e-06 | — | — |
| `isp.shoulder` | `0.0` | 0 | — | — |
| `isp.shade` | `None` | — | — | 7 |
| `isp.out16` | `False` | — | — | — |
| `isp.chroma_nr_strength` | `4` | 1 | 255 | — |
| `isp.chroma_gray_floor` | `True` | — | — | — |
| `isp.chroma_gray_y_lo` | `12.0` | 0 | — | — |
| `isp.chroma_gray_y_span` | `36.0` | 0 | — | — |
| `isp.defringe_strength` | `0.85` | 0 | — | — |
| `isp.defringe.contrast_lo` | `0.12` | 0 | 1 | — |
| `isp.defringe.contrast_hi` | `0.3` | 0 | 1 | — |
| `isp.defringe.bright_lo` | `0.35` | 0 | 1 | — |
| `isp.defringe.bright_span` | `0.2` | 0 | 1 | — |
| `isp.defringe.sobel_gain` | `4.0` | 0 | — | — |
| `isp.defringe.luma_shift` | `0.704` | 0 | 1 | — |
| `isp.defringe.max_frac` | `0.12` | 0 | 1 | — |
| `isp.sharpen.enabled` | `False` | — | — | — |
| `isp.sharpen.radius` | `1` | 1 | 64 | — |
| `isp.sharpen.threshold` | `0.0` | 0 | 1 | — |
| `isp.sharpen.amount` | `0.25` | 0 | — | — |
| `isp.sharpen.spike_thresh` | `6.0` | 0 | — | — |
| `isp.ring_mask` | `None` | — | — | 4 |
| `isp.hflip` | `False` | — | — | — |
| `isp.vflip` | `False` | — | — | — |
| `stitch.axis` | `horizontal` | — | — | horizontal, vertical |
| `stitch.min_overlap` | `None` | 8 | 2147483647 | — |
| `stitch.max_drift` | `8` | 0 | 2147483647 | — |
| `stitch.min_confidence` | `0.55` | 0 | 1 | — |
| `stitch.fallback` | `zncc` | — | — | zncc, sad |
| `stitch.curve` | `cosine` | — | — | cosine, linear, twoband, multiband, hard, overwrite |
| `stitch.blend_width` | `None` | 0 | 2147483647 | — |
| `stitch.low_band_width` | `None` | 0 | 2147483647 | — |
| `stitch.pyramid.levels` | `0` | 0 | 32 | — |
| `stitch.pyramid.scale` | `0.5` | 0.25 | 0.9 | — |
| `stitch.pyramid.coarse_size` | `128` | 16 | 65536 | — |
| `stitch.pyramid.search_radius` | `2` | 1 | 64 | — |
| `stitch.phase.enabled` | `True` | — | — | — |
| `stitch.phase.window` | `False` | — | — | — |
| `stitch.phase.threshold` | `0.15` | 0 | 1 | — |
| `stitch.phase.band_divisor` | `6` | 2 | 64 | — |
| `stitch.phase.sample_grid` | `384` | 16 | 4096 | — |
| `stitch.phase.guard_radius` | `2` | 0 | 64 | — |
| `stitch.phase.residual` | `0.22` | 0 | 0.5 | — |
| `stitch.rotation.enabled` | `False` | — | — | — |
| `stitch.rotation.min_angle` | `0.08` | 0 | 45 | — |
| `stitch.rotation.max_angle` | `5.0` | 0 | 45 | — |
| `stitch.rotation.min_gap` | `0.055` | 0 | 1 | — |
| `stitch.rotation.max_mad` | `0.4` | 0 | 45 | — |
| `stitch.rotation.tile` | `96` | 32 | 512 | — |
| `stitch.drift.enabled` | `True` | — | — | — |
| `stitch.drift.link_threshold` | `0.75` | 0 | 1 | — |
| `stitch.closure.min_overlap` | `None` | 8 | 2147483647 | — |
| `stitch.closure.max_overlap` | `None` | 8 | 2147483647 | — |
| `stitch.closure.max_drift` | `4` | 0 | 2147483647 | — |
| `stitch.closure.min_confidence` | `0.65` | 0 | 1 | — |
| `quality.mode` | `off` | — | — | off, report, filter |
| `quality.min_focus` | `20.0` | 0 | — | — |
| `quality.min_focus_ratio` | `0.15` | 0 | 1 | — |
| `quality.min_mean` | `15.0` | 0 | 255 | — |
| `quality.max_mean` | `240.0` | 0 | 255 | — |
| `quality.dark_level` | `5` | 0 | 254 | — |
| `quality.bright_level` | `250` | 1 | 255 | — |
| `quality.max_clipped_pct` | `10.0` | 0 | 100 | — |
| `quality.max_dark_pct` | `60.0` | 0 | 100 | — |
| `quality.duplicate_mae` | `0.0` | 0 | 255 | — |
| `quality.lookback` | `1` | 0 | 2147483647 | — |

`runtime.fuse_color` разрешает построчное преобразование RGB8 и объединение коррекции пересветов с цветовой обработкой. `linear_hook` сохраняет полный буфер float32. Прямой путь DPC для Bayer8 включается независимо, когда DPC завершает RAW-этап и уровень белого не выше 255.5.

Псевдонимы не дублируются в JSON. `runtime.auto_threads = True` устанавливает `runtime.threads = 0` с наследованием глобальной настройки. Значение `False` сохраняет явный лимит либо выбирает один поток. Старое имя `isp.bayer_nr_strength` читается и записывается через `isp.denoise.strength`.

`runtime.tile_size` задаёт высоту полос локальных фильтров. В `cfg.run` параметр `runtime.memory_limit_mb` задаёт бюджет активных буферов изображений ISP, включая результат. `cfg.memory_plan(raw)` показывает оценку, ограничивающий этап, число потоков и высоту полос. В `cfg.call` эти параметры относятся к временным буферам отдельных вызовов `denoise_bayer` и `sharpen_y`. Ноль отключает соответствующее ограничение.

`runtime.fuse_demosaic` объединяет Malvar для uint16 и финишную обработку при разреженной выборке AWB. `runtime.inplace_post` разрешает повторное использование RGB8 для пары chroma_nr и defringe с положительной силой коррекции. Для отражения RGB8 и RGB16 используется тот же буфер при наличии `mars_isp_flip_rgb_inplace_v1`. При наличии `post_hook` сохраняется отдельный выход.

## Справочник функций

Для каждого имени можно вызвать `cfg.call(имя, ...)`. Через `cfg.configure(имя, ...)` сохраняются явно объявленные именованные аргументы в формате JSON для этого же имени. Аргументы вызова имеют приоритет. Значения по умолчанию показаны после знака равенства. Обязательные аргументы включают входные данные. Буферы, таймеры и функции передавайте непосредственно при вызове. Полную проверку аргументов выполняет сама операция. Настройки отдельных функций не подменяют этапы внутри `cfg.run()`.

| Имена | Аргументы |
| --- | --- |
| `abi_version`, `ops.abi_version` | — |
| `absdiff`, `ops.absdiff` | `a`, `b`, `out=None`, `strict=False` |
| `acquire_stream_plane` | `shape`, `as_image=None` |
| `add_weighted`, `ops.add_weighted` | `a`, `alpha`, `b`, `beta`, `gamma=0.0`, `out=None`, `strict=False` |
| `align_sad`, `ops.align_sad` | `a`, `b`, `min_overlap_x=16`, `max_overlap_x=256`, `max_dy=8`, `stride_step=2` |
| `apply_linear_rgb`, `ops.apply_linear_rgb` | `src`, `gains=(1, 1, 1)`, `matrix=(1, 0, 0, 0, 1, 0, 0, 0, 1)`, `exposure=1.0`, `white_level=None`, `highlight_threshold=0.7`, `use_ccm=True`, `out=None` |
| `apply_lut`, `ops.apply_lut` | `src`, `lut`, `out=None`, `strict=False` |
| `apply_preview`, `ops.apply_preview` | `src`, `dst`, `matrix`, `gains`, `lift=1.0`, `gamma=1.0`, `curve=None`, `cv=None`, `log=None` |
| `apply_step`, `isp.apply_step` | `buf`, `key`, `**params` |
| `argmax`, `ops.argmax` | `src`, `**options` |
| `argmin`, `ops.argmin` | `src`, `**options` |
| `auto_wb_lift`, `ops.auto_wb_lift` | `rgb`, `matrix`, `white_level`, `use_ccm=True`, `gains=None`, `ring=(0.32, 0.78)`, `chroma_max=0.22`, `target_med=0.16`, `wb_floor=0.02`, `wb_ceil=0.9`, `gain_min=0.01`, `gain_max=4.0`, `lift_max=3.5`, `lift_deadband=1.05`, `luma_floor=0.004`, `target_samples=80000` |
| `autocontrast`, `ops.autocontrast` | `src`, `cutoff=0.0`, `out=None`, `strict=False` |
| `available`, `ops.available` | — |
| `available_steps`, `isp.available_steps` | — |
| `bayer8_stream_color`, `ops.bayer8_stream_color` | `bayer`, `pattern`, `dst`, `matrix`, `wb`, `tone`, `hflip=False`, `vflip=False` |
| `bayer_cells`, `ops.bayer_cells` | `raw`, `pattern`, `cell_step=1`, `out=None` |
| `bincount`, `ops.bincount` | `src`, `minlength=0` |
| `black_gain`, `ops.black_gain` | `src`, `black=0.0`, `gain=1.0`, `out=None` |
| `compose_maps`, `ops.compose_maps` | `width`, `height`, `steps`, `as_image=None` |
| `resize_normalize`, `ops.resize_normalize` | `src`, `width`, `height`, `swap_rb=False`, `scale=None`, `bias=0.0`, `out=None` |
| `threshold_count`, `ops.threshold_count` | `src`, `thresh`, `maxval=None`, `out=None` |
| `black_level`, `ops.black_level` | `raw`, `black_pct`, `white_level=1023.0` |
| `blend_feather`, `ops.blend_feather` | `left`, `right`, `dx`, `dy=0`, `cosine=True`, `out=None` |
| `build_borehole_unwrap_maps`, `isp.build_borehole_unwrap_maps` | `cx`, `cy`, `rho_inner`, `rho_outer`, `rho_wall=None`, `out_width=None`, `out_height=None`, `gamma_step_deg=None`, `as_image=None` |
| `build_borehole_wall_maps`, `isp.build_borehole_wall_maps` | `cx`, `cy`, `rho_inner`, `rho_outer`, `rho_wall`, `projection='equisolid'`, `fov_deg=180.0`, `out_width=None`, `out_height=None`, `min_rho_ratio=0.3`, `max_theta_deg=89.0`, `z_step=1.0`, `as_image=None` |
| `build_defect_map`, `isp.build_defect_map` | `dark_plane`, `white_level=1023.0`, `min_dn_10bit=6.0`, `sigma=8.0`, `ref_white_level=1023.0` |
| `build_fisheye_undistort_maps`, `isp.build_fisheye_undistort_maps` | `h`, `w`, `cx`, `cy`, `radius`, `projection='linear'`, `fov=360.0`, `theta_min_deg=0.0`, `out_w=None`, `out_h=None`, `x0=0`, `x1=None`, `y0=0`, `y1=None`, `with_delta=False`, `as_image=None` |
| `clahe`, `cv.clahe`, `ops.clahe` | `src`, `clip_limit=2.0`, `tile_grid=(8, 8)`, `out=None`, `strict=False` |
| `clip`, `ops.clip` | `src`, `lo`, `hi`, `out=None` |
| `compress_strip_bgr`, `ops.compress_strip_bgr`, `io.compress_strip_bgr` | `bgr`, `adler_in=1`, `level=1` |
| `concatenate`, `ops.concatenate` | `inputs`, `axis=0`, `out=None` |
| `convert`, `ops.convert` | `src`, `mode`, `out=None`, `strict=False` |
| `copy_contiguous`, `ops.copy_contiguous` | `src`, `out=None` |
| `copy_masked`, `cv.copy_masked`, `ops.copy_masked` | `src`, `mask`, `dst`, `strict=False` |
| `copy_stream_plane` | `plane` |
| `correct_defect_pixels`, `ops.correct_defect_pixels` | `plane`, `white_level`, `defect_map=None`, `abs_thr_10bit=12.0`, `rel_thr=0.3`, `keep_u16=False`, `keep_u8=False`, `out=None` |
| `count_nonzero`, `ops.count_nonzero` | `src`, `**options` |
| `crop`, `ops.crop` | `src`, `x0`, `y0`, `width`, `height`, `out=None`, `strict=False` |
| `crop_roi` | `frame`, `roi`, `min_side=128` |
| `crop_roi_with_norm` | `frame`, `roi`, `min_side=128` |
| `cumsum`, `ops.cumsum` | `src`, `axis=None`, `out=None` |
| `decode_jpeg`, `ops.decode_jpeg`, `io.decode_jpeg` | `data`, `strict=False`, `as_image=None` |
| `decode_png`, `ops.decode_png`, `io.decode_png` | `data`, `strict=False`, `as_image=None` |
| `defringe`, `ops.defringe` | `rgb`, `strength=0.85`, `contrast_lo=0.12`, `contrast_hi=0.3`, `bright_lo=0.35`, `bright_span=0.2`, `sobel_gain=4.0`, `luma_shift=0.704`, `max_frac=0.12` |
| `delta_e76`, `ops.delta_e76` | `left`, `right`, `out=None` |
| `demosaic`, `ops.demosaic` | `raw`, `pattern`, `out=None`, `method='ea'` |
| `denoise_bayer`, `ops.denoise_bayer` | `raw`, `strength=1.0`, `white_level=1023.0`, `radius=2`, `tile_size=0`, `memory_limit_mb=0` |
| `denoise_chroma`, `ops.denoise_chroma` | `rgb`, `strength=4`, `gray_floor=True`, `gray_y_lo=12.0`, `gray_y_span=36.0`, `out=None` |
| `diff`, `ops.diff` | `src`, `axis=-1`, `out=None` |
| `dilate`, `cv.dilate`, `ops.dilate` | `src`, `ksize=3`, `out=None` |
| `discover` | — |
| `discover_cti_files` | `extra_dirs=None`, `reset_cache=False` |
| `embed_jpeg_roi_tag` | `jpeg`, `roi` |
| `encode_jpeg`, `ops.encode_jpeg`, `io.encode_jpeg` | `frame`, `quality=70`, `bgr=False`, `full_chroma=False`, `dpi=None`, `strict=False` |
| `encode_png`, `ops.encode_png`, `io.encode_png` | `frame`, `level=1`, `dpi=None`, `px_per_meter=None`, `strict=False` |
| `encode_png16_gray`, `ops.encode_png16_gray`, `io.encode_png16_gray` | `raw`, `level=3` |
| `equalize`, `ops.equalize` | `src`, `out=None`, `strict=False` |
| `erode`, `cv.erode`, `ops.erode` | `src`, `ksize=3`, `out=None` |
| `estimate_cfa_black`, `ops.estimate_cfa_black` | `raw`, `pattern='RGGB'`, `white_level=1023.0`, `max_dn8=20.0`, `skip_dn8=1.0`, `rim_frac=0.9`, `hi_rim_frac=0.15`, `hi_fb_frac=0.08`, `percentile=0.05` |
| `extract_jpeg_roi_tag` | `jpeg` |
| `filter2d`, `cv.filter2d`, `ops.filter2d` | `src`, `kernel`, `out=None`, `strict=False` |
| `finish_still_rgb`, `ops.finish_still_rgb` | `rgb`, `gains`, `matrix`, `lift`, `lut=None`, `white_level=255.0`, `use_ccm=True`, `highlight_threshold=0.7`, `gamma=1.0`, `shoulder=0.0`, `shade=None`, `green_clip_frac=None`, `out=None` |
| `flip`, `ops.flip` | `src`, `hflip=False`, `vflip=False`, `out=None`, `strict=False` |
| `flip_rgb`, `ops.flip_rgb` | `frame`, `hflip=False`, `vflip=False`, `out=None` |
| `flip_roi_norm` | `roi`, `hflip=False`, `vflip=False` |
| `focus_score`, `cv.focus_score`, `ops.focus_score` | `src`, `strict=False` |
| `temperature_profile`, `ops.temperature_profile` | `profiles`, `temperature`, `out=None` |
| `correct_chromatic`, `ops.correct_chromatic` | `src`, `red=(0,0,1)`, `blue=(0,0,1)`, `center=None`, `out=None` |
| `fit_ccm`, `ops.fit_ccm` | `measured`, `target` |
| `merge_hdr`, `ops.merge_hdr` | `frames`, `exposures`, `reference=None`, `white_level=None`, `motion=0.08`, `out=None` |
| `exposure_fusion`, `ops.exposure_fusion` | `frames`, `exposures`, `reference=None`, `white_level=None`, `motion=0.08`, `out=None` |
| `temporal_raw`, `ops.temporal_raw` | `frames`, `reference=-1`, `threshold=12.0`, `out=None` |
| `local_tone_map`, `ops.local_tone_map` | `src`, `sigma=3.0`, `shadows=0.5`, `shoulder=1.0`, `out=None` |
| `calibrate_raw`, `ops.calibrate_raw` | `raw`, `dark=None`, `flat=None`, `pattern="RGGB"`, `white_level=None`, `equalize_green=False`, `max_gain=4.0`, `out=None` |
| `recommend_exposure`, `ops.recommend_exposure` | `raw`, `current_us`, `white_level=None`, `roi=None`, `target=0.35`, `clip_frac=0.98`, `max_clipped=0.01`, `max_step_ev=0.25`, `min_us=1`, `max_us=1000000` |
| `frame_stats`, `ops.frame_stats` | `buf`, `white_level=None`, `clip_frac=0.98`, `step=0` |
| `gaussian_blur`, `cv.gaussian_blur`, `ops.gaussian_blur` | `src`, `sigma`, `out=None` |
| `get_num_threads` | — |
| `histogram`, `ops.histogram` | `src`, `strict=False` |
| `hotpix_cfa`, `ops.hotpix_cfa` | `raw`, `sigma=6.0` |
| `imread`, `io.imread` | `path`, `page=0`, `max_bytes=536870912` |
| `imdecode`, `io.imdecode` | `data`, `page=0`, `max_bytes=536870912` |
| `image_info`, `io.image_info` | `source`, `page=0`, `max_bytes=536870912` |
| `imwrite`, `io.imwrite` | `path`, `frame`, `format=None`, `rows_per_strip=64`, параметры кодека |
| `imencode`, `io.imencode` | `frame`, `format`, `rows_per_strip=64`, параметры кодека |
| `decode_camera`, `io.decode_camera` | `data`, `width`, `height`, `format`, `strides=None`, `matrix="bt601"`, `full_range=False`, `bgr=False`, `as_image=None` |
| `in_range`, `cv.in_range`, `ops.in_range` | `src`, `lower`, `upper`, `out=None`, `strict=False` |
| `info` | — |
| `integral`, `cv.integral`, `ops.integral` | `src`, `out=None`, `strict=False` |
| `interp`, `ops.interp` | `src`, `xp`, `fp`, `out=None` |
| `invert`, `ops.invert` | `src`, `out=None`, `strict=False` |
| `lab_to_rgb`, `ops.lab_to_rgb` | `src`, `dtype='float32'`, `out=None` |
| `laplacian`, `cv.laplacian`, `ops.laplacian` | `src`, `out=None`, `strict=False` |
| `load_defect_map`, `isp.load_defect_map` | `path`, `log=None`, `as_image=None` |
| `lsc_mesh`, `ops.lsc_mesh` | `buf`, `mesh` |
| `mask_ring`, `ops.mask_ring` | `rgb`, `cx`, `cy`, `core_mask=0.0`, `rim_mask=0.0` |
| `match_template`, `cv.match_template`, `ops.match_template` | `image`, `template`, `method='zncc'`, `out=None`, `strict=False` |
| `mean`, `ops.mean` | `src`, `**options` |
| `median`, `ops.median` | `src`, `**options` |
| `median_blur`, `cv.median_blur`, `ops.median_blur` | `src`, `ksize=3`, `out=None`, `strict=False` |
| `median_mad`, `ops.median_mad` | `src`, `strict=False` |
| `merge_channels`, `ops.merge_channels` | `planes`, `out=None`, `strict=False` |
| `minmax`, `ops.minmax` | `src`, `strict=False` |
| `mse`, `ops.mse` | `left`, `right` |
| `neutralize_clipped`, `ops.neutralize_clipped` | `rgb`, `white_level`, `gains`, `green_frac=0.98` |
| `noise_sigma`, `cv.noise_sigma`, `ops.noise_sigma` | `src` |
| `normalize`, `ops.normalize` | `src`, `lo=0`, `hi=None`, `out=None` |
| `ops.denoise_chroma_defringe` | `rgb`, `chroma_strength=4`, `gray_floor=True`, `gray_y_lo=12.0`, `gray_y_span=36.0`, `defringe_strength=0.85`, `contrast_lo=0.12`, `contrast_hi=0.3`, `bright_lo=0.35`, `bright_span=0.2`, `sobel_gain=4.0`, `luma_shift=0.704`, `max_frac=0.12`, `out=None` |
| `pad`, `ops.pad` | `src`, `padding`, `mode='constant'`, `value=0.0`, `out=None`, `strict=False` |
| `parse_stream_roi` | `text` |
| `percentile`, `ops.percentile` | `src`, `q`, `**options` |
| `phase_correlate`, `cv.phase_correlate`, `ops.phase_correlate` | `reference`, `moving`, `window=False` |
| `polar_unwrap`, `ops.polar_unwrap` | `src`, `cx`, `cy`, `r_inner`, `r_outer`, `out_w=None`, `out_h=None`, `start_angle_deg=0.0`, `sweep_deg=360.0`, `interpolation='bilinear'`, `border_value=0`, `out=None` |
| `prefer_usb_cti` | `paths` |
| `preview_tables`, `ops.preview_tables` | `gains`, `lift=1.0`, `gamma=1.0`, `curve=None`, `as_image=None` |
| `psnr`, `ops.psnr` | `left`, `right`, `data_range=None` |
| `quantile`, `ops.quantile` | `src`, `q`, `**options` |
| `radial_shade`, `ops.radial_shade` | `rgb`, `cx`, `cy`, `edge=0.3`, `start=1300.0`, `slope=170.0`, `ref_r=1895.0`, `boost=5.0` |
| `register_cti_dirs` | `*dirs` |
| `release_stream_plane` | `plane` |
| `remap`, `ops.remap` | `src`, `map_x`, `map_y`, `interpolation='bilinear'`, `border_mode='constant'`, `border_value=0`, `out=None` |
| `resize`, `ops.resize` | `src`, `width=None`, `height=None`, `dsize=None`, `fx=None`, `fy=None`, `mode='area'`, `interpolation=None`, `out=None`, `strict=False` |
| `rgb_to_lab`, `ops.rgb_to_lab` | `src`, `out=None` |
| `rgb_to_xyz`, `ops.rgb_to_xyz` | `src`, `out=None` |
| `rgb_to_yuv`, `ops.rgb_to_yuv` | `src`, `out=None` |
| `rho_per_focal`, `isp.rho_per_focal` | `projection`, `theta` |
| `richardson_lucy`, `cv.richardson_lucy`, `ops.richardson_lucy` | `src`, `sigma`, `iterations=10`, `out=None` |
| `roll`, `ops.roll` | `src`, `shift`, `axis=None`, `out=None` |
| `rot90`, `ops.rot90` | `src`, `k=1`, `out=None`, `strict=False` |
| `rotate`, `ops.rotate` | `src`, `angle_deg`, `center=None`, `scale=1.0`, `dsize=None`, `border_value=0`, `out=None`, `strict=False` |
| `save_jpeg`, `ops.save_jpeg`, `io.save_jpeg` | `path`, `frame`, `quality=70`, `bgr=False`, `full_chroma=False`, `dpi=None`, `strict=False` |
| `save_png`, `ops.save_png`, `io.save_png` | `path`, `frame`, `level=1`, `dpi=None`, `px_per_meter=None`, `strict=False` |
| `scale_clamp`, `ops.scale_clamp` | `src`, `gain=1.0`, `bias=0.0`, `lo=0.0`, `hi=255.0`, `dtype=None`, `out=None`, `strict=False` |
| `seam_metrics`, `ops.seam_metrics` | `left`, `right` |
| `set_gentl_log_fn` | `fn` |
| `set_num_threads` | `n` |
| `sharpen_y`, `ops.sharpen_y` | `rgb`, `amount=0.25`, `spike_thresh=6.0`, `radius=1`, `threshold=0.0`, `tile_size=0`, `memory_limit_mb=0` |
| `simd_caps` | — |
| `sobel`, `cv.sobel`, `ops.sobel` | `src`, `out_gx=None`, `out_gy=None` |
| `split_channels`, `ops.split_channels` | `src`, `strict=False` |
| `srgb_lut`, `ops.srgb_lut` | `white_level=255.0`, `gamma=1.0`, `shoulder=0.0`, `out16=False`, `native_buffer=None` |
| `ssim`, `ops.ssim` | `left`, `right`, `data_range=None` |
| `stack`, `ops.stack` | `inputs`, `axis=0`, `out=None` |
| `statistics`, `ops.statistics` | `src`, `per_channel=False`, `mask=None`, `roi=None`, `percentiles=()`, `ddof=0`, `histogram=False`, `fields=None`, `nonfinite='raise'` |
| `std`, `ops.std` | `src`, `**options` |
| `stitch.align_halves` | `top`, `bottom`, `rotate_bottom_180=False`, `min_overlap=40`, `max_overlap=None`, `max_drift_x=120` |
| `stitch.align_horizontal_sectors` | `sa`, `sb`, `sectors`, `limit` |
| `stitch.align_pyramid` | `frames`, `axis='horizontal'`, `min_overlap=None`, `max_drift=8`, `phase_threshold=0.15`, `min_confidence=0.55`, `fallback='zncc'`, `correct_drift=True` |
| `stitch.align_sad` | `prev`, `next`, `min_overlap_x=16`, `max_overlap_x=128`, `max_dy=8`, `stride_step=2`, `axis='horizontal'`, `metric='sad'`, `roi_margin=0.0`, `coarse_to_fine=True` |
| `stitch.align_vertical_sectors` | `top`, `bottom`, `sectors`, `start_row`, `end_row` |
| `stitch.close_panorama` | `strip`, `min_overlap`, `max_overlap`, `max_drift=4`, `axis='horizontal'`, `min_confidence=0.65` |
| `stitch.correct_tilt` | `reference`, `moving`, `dx=0`, `dy=0`, `border_value=0` |
| `stitch.equalize_seam_ramp` | `strip`, `tail`, `smooth_radius=120`, `gain_clamp=(0.7, 1.45)` |
| `stitch.estimate_halves_tilt` | `top`, `bottom`, `dy`, `dx` |
| `stitch.estimate_rotation` | `reference`, `moving`, `dx=0`, `dy=0` |
| `stitch.flip_180` | `arr` |
| `stitch.frame_quality` | `frames`, `min_focus=20.0`, `min_focus_ratio=0.15`, `min_mean=15.0`, `max_mean=240.0`, `max_clipped_pct=10.0`, `max_dark_pct=60.0`, `duplicate_mae=0.0`, `lookback=1` |
| `stitch.stitch_fixed` | `frames`, `dx`, `dy=0`, `curve='cosine'`, `blend_width=None`, `gain_match=False`, `axis='horizontal'`, `low_band_width=None`, `gain_mode='luma'`, `gain_clamp=(0.75, 1.35)` |
| `stitch.stitch_fixed_to_png` | `frames`, `out_path`, `dx`, `dy=0`, `curve='twoband'`, `blend_width=None`, `gain_match=False`, `axis='horizontal'`, `low_band_width=None`, `gain_mode='luma'`, `gain_clamp=(0.75, 1.35)` |
| `stitch.stitch_fixed_to_raw` | `frames`, `out_path`, `dx`, `dy=0`, `curve='twoband'`, `blend_width=None`, `gain_match=False`, `axis='horizontal'`, `low_band_width=None`, `gain_mode='luma'`, `gain_clamp=(0.75, 1.35)` |
| `stitch.stitch_stream` | `frames`, `out_path`, `length`, `reorder=0`, `late='error'`, `curve='cosine'`, `blend_width=None`, `low_band_width=None`, `axis='horizontal'`, `gain_match=False`, `gain_mode='luma'`, `gain_clamp=(0.75, 1.35)` |
| `stitch.stitch_halves` | `top`, `bottom`, `rotate_bottom_180=True`, `offset=None`, `min_overlap=150`, `max_overlap=None`, `max_drift_x=120`, `seam_overlap=140`, `curve='twoband'`, `blend_width=6`, `low_band_width=48`, `gain_match=True`, `gain_mode='rgb'`, `crop_margins=True`, `auto_rotate=True`, `use_dp_seam=True`, `feather_radius=2` |
| `stitch.stitch_halves_with_report` | `top`, `bottom`, `rotate_bottom_180=True`, `offset=None`, `min_overlap=150`, `max_overlap=None`, `max_drift_x=120`, `seam_overlap=140`, `curve='twoband'`, `blend_width=6`, `low_band_width=48`, `gain_match=True`, `gain_mode='rgb'`, `crop_margins=True`, `auto_rotate=True`, `use_dp_seam=True`, `feather_radius=2` |
| `stitch.stitch_placed` | `frames`, `placements`, `curve='hard'`, `blend_width=None`, `low_band_width=None`, `axis='horizontal'` |
| `stitch.stitch_pyramid_with_report` | `frames`, `axis='horizontal'`, `curve='cosine'`, `blend_width=None`, `low_band_width=None`, `correct_rotation=False`, `quality='off'`, `quality_options=None`, `min_rotation=0.08`, `timings=None`, `**options` |
| `stitch.stitch_sad` | `frames`, `min_overlap_x=16`, `max_overlap_x=128`, `max_dy=8`, `stride_step=2`, `curve='cosine'`, `blend_width=None`, `gain_match=False`, `axis='horizontal'`, `low_band_width=None`, `gain_mode='luma'`, `gain_clamp=(0.75, 1.35)`, `metric='sad'`, `roi_margin=0.0`, `coarse_to_fine=True`, `min_confidence=0.0` |
| `stitch.stitch_sad_with_report` | `frames`, `min_overlap_x=16`, `max_overlap_x=128`, `max_dy=8`, `stride_step=2`, `curve='cosine'`, `blend_width=None`, `gain_match=False`, `axis='horizontal'`, `low_band_width=None`, `gain_mode='luma'`, `gain_clamp=(0.75, 1.35)`, `metric='sad'`, `roi_margin=0.0`, `coarse_to_fine=True`, `min_confidence=0.0` |
| `stitch.stitch_vertical_seam` | `top`, `bottom`, `dy`, `feather_radius=2`, `gain_match=True`, `gain_clamp=(0.75, 1.35)` |
| `sum`, `ops.sum` | `src`, `**options` |
| `temporal_denoise_bgra`, `cv.temporal_denoise_bgra`, `ops.temporal_denoise_bgra` | `cur`, `prev`, `out=None`, `alpha=0.3`, `motion_threshold=10` |
| `theta_from_rho_per_focal`, `isp.theta_from_rho_per_focal` | `projection`, `x` |
| `threshold`, `cv.threshold`, `ops.threshold` | `src`, `thresh=127.0`, `maxval=255.0`, `mode='binary'`, `out=None`, `strict=False` |
| `transpose`, `ops.transpose` | `src`, `transverse=False`, `out=None`, `strict=False` |
| `try_apply`, `ops.try_apply` | `cv`, `src`, `dst`, `matrix`, `wb`, `tone`, `log=None`, `hflip=False`, `vflip=False` |
| `unpack_raw`, `ops.unpack_raw` | `data`, `width`, `height`, `packing`, `stride=None`, `out=None`, `as_image=None` |
| `unpack_mono10`, `ops.unpack_mono10` | `data`, `width`, `height`, `padding=0`, `as_image=None` |
| `var`, `ops.var` | `src`, `**options` |
| `where`, `ops.where` | `mask`, `x`, `y`, `out=None` |
| `write_dng`, `io.write_dng` | `path`, `plane`, `kind='rggb'`, `white_level=1023`, `black_level=0.0`, `camera_model='Mars5470S-18uc'`, `camera_make='ContrasTech'`, `color_matrix=None`, `as_shot_neutral=None`, `illuminant=21`, `orientation=1` |
| `xyz_to_rgb`, `ops.xyz_to_rgb` | `src`, `dtype='float32'`, `out=None` |
| `yuv_to_rgb`, `ops.yuv_to_rgb` | `src`, `dtype='float32'`, `out=None` |

## Классы

Открытые методы ниже перечислены отдельно. Для них используйте параметры конструктора и метода объекта.

| Класс | Методы |
| --- | --- |
| `Config` | `active`, `align`, `as_dict`, `call`, `close_panorama`, `configure`, `enable_step`, `for_camera`, `frame_quality`, `from_dict`, `load`, `memory_plan`, `operations`, `phase_correlate`, `pipeline`, `ranges`, `remember_camera`, `reset`, `run`, `save`, `set_bit_depth`, `stitch_frames`, `to_dict`, `update`, `validate` |
| `Image` | `argmax`, `argmin`, `bincount`, `clip`, `copy`, `count_nonzero`, `cumsum`, `diff`, `from_buffer`, `gamma`, `interp`, `mean`, `median`, `normalize`, `percentile`, `quantile`, `resize`, `roll`, `save`, `statistics`, `std`, `sum`, `var` |
| `NativeBayerStream` | `open`, `read_into`, `verify` |
| `IspPipeline` | `describe`, `fisheye`, `from_dict`, `memory_plan`, `run`, `run_stream`, `standard`, `to_dict` |
| `IspWorkspace` | `get_demosaic`, `get_out`, `get_post`, `get_raw` |
| `AravisBackend` | `BufferStatus`, `Camera`, `get_device_id`, `get_n_devices`, `update_device_list` |
| `AravisCamera` | `apply_capture_controls`, `apply_normalized_roi`, `close`, `configure_software_trigger`, `create_capture_stream`, `execute_command`, `get_boolean`, `get_device`, `get_float`, `get_height`, `get_height_bounds`, `get_integer`, `get_integer_increment`, `get_region`, `get_sensor_size`, `get_string`, `get_width`, `get_width_bounds`, `new`, `pick_capture_format`, `set_binning`, `set_boolean`, `set_float`, `set_integer`, `set_region`, `set_string`, `software_trigger`, `start_acquisition`, `stop_acquisition` |
| `AravisFrame` | `close`, `get_data`, `get_data_size`, `get_image_height`, `get_image_padding`, `get_image_width`, `get_status` |
| `AravisStream` | `close`, `pop_latest_buffer`, `push_buffer`, `timeout_pop_buffer`, `try_pop_buffer` |
| `GentlAravis` | `Buffer`, `BufferStatus`, `Camera`, `get_device_id`, `get_n_devices`, `open_camera`, `release_all`, `update_device_list` |
| `GentlBuffer` | `get_data`, `get_data_size`, `get_image_height`, `get_image_padding`, `get_image_width`, `get_status` |
| `GentlCamera` | `close`, `create_stream`, `execute_command`, `fetch_buffer`, `get_boolean`, `get_device`, `get_float`, `get_height`, `get_height_bounds`, `get_integer`, `get_payload`, `get_sensor_size`, `get_string`, `get_width`, `get_width_bounds`, `set_binning`, `set_boolean`, `set_float`, `set_integer`, `set_region`, `set_string`, `software_trigger`, `start_acquisition`, `stop_acquisition` |
| `GentlStream` | `push_buffer`, `timeout_pop_buffer`, `try_pop_buffer` |
| `RawStacker` | `add`, `result` |
| `LatestFramePipeline` | `check`, `close`, `submit` |
| `PlanePool` | `acquire`, `copy`, `release` |
