"""Metric collection callbacks for Conditional Node Field training."""

import hashlib
import inspect
import os
from pathlib import Path
import tempfile
from typing import Callable, Dict, Mapping
import time

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import networkx as nx
import pytorch_lightning as pl
import torch

from nodefield.utils.runtime_utils import get_runtime_logger, verbose_log

logger = get_runtime_logger(__name__)


class MetricsLogger(pl.callbacks.Callback):
    """Collect end-of-epoch metrics into the module's history lists."""

    def on_fit_start(self, trainer, pl_module):
        now = time.time()
        pl_module._fit_start_time = now
        pl_module._epoch_started_at = None
        pl_module._epoch_duration_seconds = []
        pl_module._last_eta_seconds = None
        pl_module._last_eta_logged_at = None
        pl_module._ema_metrics = {}

    @staticmethod
    def _format_duration(seconds: float) -> str:
        total_seconds = max(0, int(round(float(seconds))))
        hours, remainder = divmod(total_seconds, 3600)
        minutes, secs = divmod(remainder, 60)
        return f"{hours:d}h {minutes:02d}m {secs:02d}s"

    @staticmethod
    def _format_metric_value(value: float) -> str:
        magnitude = abs(float(value))
        if magnitude >= 1000.0:
            return f"{value:>9.1f}"
        if magnitude >= 100.0:
            return f"{value:>9.2f}"
        if magnitude >= 10.0:
            return f"{value:>9.3f}"
        if magnitude >= 1.0:
            return f"{value:>9.4f}"
        if magnitude == 0.0:
            return f"{value:>9.4f}"
        return f"{value:>9.5f}"

    @staticmethod
    def _component_summary(pl_module, metrics: Dict[str, torch.Tensor], prefix: str):
        component_specs = [
            ("node_field", "node_field", 1.0),
            ("embedding_mixture", "embedding_mixture", float(getattr(pl_module, "lambda_embedding_mixture_importance", 0.0))),
            ("deg", "deg_ce", float(getattr(pl_module, "lambda_degree_importance", 1.0))),
            ("exist", "exist", float(getattr(pl_module, "lambda_node_exist_importance", 1.0))),
            ("node_count", "node_count_loss", float(getattr(pl_module, "lambda_node_count_importance", 0.0))),
            ("node_label", "node_label_ce", float(getattr(pl_module, "lambda_node_label_importance", 1.0))),
            ("edge_label", "edge_label_ce", float(getattr(pl_module, "lambda_edge_label_importance", 1.0))),
            (
                "edge",
                "edge_ce",
                float(getattr(pl_module, "lambda_direct_edge_importance", 1.0)),
            ),
            ("edge_count", "edge_count_loss", float(getattr(pl_module, "lambda_edge_count_importance", 0.0))),
            (
                "deg_edge_consistency",
                "degree_edge_consistency_loss",
                float(getattr(pl_module, "lambda_degree_edge_consistency_importance", 0.0)),
            ),
            (
                "aux",
                "aux_locality_ce",
                float(getattr(pl_module, "lambda_auxiliary_edge_importance", 1.0)),
            ),
        ]

        components = []
        total = 0.0
        for label, metric_name, scale in component_specs:
            key = f"{prefix}_{metric_name}"
            if key not in metrics:
                continue
            raw_value = float(metrics[key].item())
            weighted_value = raw_value * scale
            total += weighted_value
            components.append((label, raw_value, weighted_value))

        if not components:
            return 0.0, [], None, 0.0

        denominator = total if total > 0 else 1.0
        dominant_label, *_rest, dominant_weighted = max(components, key=lambda item: item[2])
        normalized_components = [
            (label, raw, weighted, weighted / denominator)
            for label, raw, weighted in components
        ]
        return total, normalized_components, dominant_label, dominant_weighted / denominator

    @staticmethod
    def _update_ema_metric(trainer, pl_module, metric_name: str, metric_value: float) -> float:
        alpha = float(getattr(pl_module, "early_stopping_ema_alpha", 0.3))
        if not 0.0 < alpha <= 1.0:
            alpha = 0.3
        previous = pl_module._ema_metrics.get(metric_name)
        ema_value = metric_value if previous is None else alpha * metric_value + (1.0 - alpha) * previous
        pl_module._ema_metrics[metric_name] = float(ema_value)
        ema_key = f"{metric_name}_ema"
        ema_tensor = torch.tensor(float(ema_value), dtype=torch.float32)
        trainer.callback_metrics[ema_key] = ema_tensor
        if hasattr(trainer, "logged_metrics") and isinstance(trainer.logged_metrics, dict):
            trainer.logged_metrics[ema_key] = ema_tensor
        return float(ema_value)

    @staticmethod
    def _recent_epoch_seconds(pl_module) -> float | None:
        durations = getattr(pl_module, "_epoch_duration_seconds", [])
        if not durations:
            return None
        window = durations[-min(5, len(durations)):]
        ordered = sorted(float(value) for value in window)
        middle = len(ordered) // 2
        if len(ordered) % 2:
            return ordered[middle]
        return 0.5 * (ordered[middle - 1] + ordered[middle])

    def on_train_epoch_start(self, trainer, pl_module):
        pl_module._epoch_started_at = time.time()

    def on_train_epoch_end(self, trainer, pl_module):
        m = trainer.callback_metrics
        pl_module.train_losses.append(m.get("train_total", torch.tensor(0.0)).item())
        pl_module.train_deg_ce.append(m.get("train_deg_ce", torch.tensor(0.0)).item())
        pl_module.train_node_field.append(
            m.get("train_node_field", torch.tensor(0.0)).item()
        )
        if hasattr(pl_module, "train_exist"):
            pl_module.train_exist.append(m.get("train_exist", torch.tensor(0.0)).item())
        if hasattr(pl_module, "train_node_label_ce"):
            pl_module.train_node_label_ce.append(m.get("train_node_label_ce", m.get("train_label_ce", torch.tensor(0.0))).item())
        elif hasattr(pl_module, "train_label_ce"):
            pl_module.train_label_ce.append(m.get("train_label_ce", m.get("train_node_label_ce", torch.tensor(0.0))).item())
        if hasattr(pl_module, "train_edge_label_ce"):
            pl_module.train_edge_label_ce.append(m.get("train_edge_label_ce", torch.tensor(0.0)).item())
        if getattr(pl_module, "use_locality_supervision", False):
            pl_module.train_edge_loss.append(m.get("train_edge_ce", m.get("train_edge_loss", torch.tensor(0.0))).item())
            pl_module.train_edge_acc.append(m.get("train_edge_acc", torch.tensor(0.0)).item())
        if getattr(pl_module, "use_auxiliary_locality_supervision", False):
            pl_module.train_aux_edge_loss.append(m.get("train_aux_locality_ce", m.get("train_aux_edge_loss", torch.tensor(0.0))).item())
            pl_module.train_aux_edge_acc.append(m.get("train_aux_edge_acc", torch.tensor(0.0)).item())

    def on_validation_epoch_start(self, trainer, pl_module):
        current_epoch = int(getattr(trainer, "current_epoch", -1)) + 1
        setattr(pl_module, "_validation_epoch_started_at", time.time())
        verbose_log(pl_module, f"epoch {current_epoch}: starting validation", level=2)

    def on_validation_epoch_end(self, trainer, pl_module):
        now = time.time()
        epoch_started_at = getattr(pl_module, "_epoch_started_at", None)
        if epoch_started_at is not None:
            durations = getattr(pl_module, "_epoch_duration_seconds", None)
            if durations is None:
                durations = []
                pl_module._epoch_duration_seconds = durations
            durations.append(max(0.0, now - float(epoch_started_at)))
            del durations[:-20]
        m = trainer.callback_metrics
        pl_module.val_losses.append(m.get("val_total", torch.tensor(0.0)).item())
        pl_module.val_deg_ce.append(m.get("val_deg_ce", torch.tensor(0.0)).item())
        pl_module.val_node_field.append(
            m.get("val_node_field", torch.tensor(0.0)).item()
        )
        if hasattr(pl_module, "val_exist"):
            pl_module.val_exist.append(m.get("val_exist", torch.tensor(0.0)).item())
        if hasattr(pl_module, "val_node_label_ce"):
            pl_module.val_node_label_ce.append(m.get("val_node_label_ce", m.get("val_label_ce", torch.tensor(0.0))).item())
        elif hasattr(pl_module, "val_label_ce"):
            pl_module.val_label_ce.append(m.get("val_label_ce", m.get("val_node_label_ce", torch.tensor(0.0))).item())
        if hasattr(pl_module, "val_edge_label_ce"):
            pl_module.val_edge_label_ce.append(m.get("val_edge_label_ce", torch.tensor(0.0)).item())
        if getattr(pl_module, "use_locality_supervision", False):
            pl_module.val_edge_loss.append(m.get("val_edge_ce", m.get("val_edge_loss", torch.tensor(0.0))).item())
            pl_module.val_edge_acc.append(m.get("val_edge_acc", torch.tensor(0.0)).item())
        if getattr(pl_module, "use_auxiliary_locality_supervision", False):
            pl_module.val_aux_edge_loss.append(m.get("val_aux_locality_ce", m.get("val_aux_edge_loss", torch.tensor(0.0))).item())
            pl_module.val_aux_edge_acc.append(m.get("val_aux_edge_acc", torch.tensor(0.0)).item())
        self._update_ema_metric(trainer, pl_module, "val_total", pl_module.val_losses[-1])
        self._update_ema_metric(
            trainer,
            pl_module,
            "val_node_field",
            pl_module.val_node_field[-1],
        )

        verbose_level = 0
        try:
            verbose_level = int(getattr(pl_module, "verbose", 0))
        except (TypeError, ValueError):
            verbose_level = 1 if getattr(pl_module, "verbose", False) else 0
        if verbose_level >= 2:
            started_at = getattr(pl_module, "_validation_epoch_started_at", None)
            if started_at is not None:
                verbose_log(
                    pl_module,
                    f"epoch {int(getattr(trainer, 'current_epoch', -1)) + 1}: finished validation in "
                    f"{max(0.0, time.time() - float(started_at)):.2f}s",
                    level=1,
                )
        if verbose_level >= 1:
            interval = int(getattr(pl_module, "verbose_epoch_interval", 10))
            current_epoch = int(getattr(trainer, "current_epoch", -1)) + 1
            if interval > 0 and (current_epoch % interval == 0):
                train_total, train_components, train_dominant, train_dominant_share = self._component_summary(pl_module, m, "train")
                val_total, val_components, val_dominant, val_dominant_share = self._component_summary(pl_module, m, "val")
                max_epochs = getattr(trainer, "max_epochs", None)
                eta_label = None
                next_output_eta_label = None
                next_output_epochs = None
                if (
                    isinstance(max_epochs, int)
                    and max_epochs > 0
                    and current_epoch > 0
                ):
                    remaining_epochs = max(0, max_epochs - current_epoch)
                    recent_epoch_seconds = self._recent_epoch_seconds(pl_module)
                    if recent_epoch_seconds is None:
                        fit_start_time = getattr(pl_module, "_fit_start_time", None)
                        if fit_start_time is not None:
                            elapsed_seconds = max(0.0, now - float(fit_start_time))
                            recent_epoch_seconds = elapsed_seconds / float(current_epoch)
                    if recent_epoch_seconds is not None:
                        eta_seconds = remaining_epochs * float(recent_epoch_seconds)
                        next_output_epochs = min(interval, remaining_epochs)
                        if next_output_epochs > 0:
                            next_output_eta_label = self._format_duration(
                                next_output_epochs * float(recent_epoch_seconds)
                            )
                        # Do not clamp against the previous estimate.  A transient
                        # zero (for example while a very short epoch is being
                        # timed) would otherwise pin every subsequent ETA at zero.
                        # The recent-epoch median above is already robust to timing
                        # noise and lets the estimate recover when epoch duration
                        # changes.
                        pl_module._last_eta_seconds = eta_seconds
                        pl_module._last_eta_logged_at = now
                        eta_label = self._format_duration(eta_seconds)
                epoch_label = (
                    f"Epoch {current_epoch}/{max_epochs}"
                    if isinstance(max_epochs, int) and max_epochs > 0
                    else f"Epoch {current_epoch}"
                )
                if eta_label is not None:
                    epoch_label += f" | ETA {eta_label}"
                if next_output_eta_label is not None:
                    epoch_label += (
                        f" | Next output ETA {next_output_eta_label}"
                        f" ({next_output_epochs} epochs)"
                    )
                ordered_labels = []
                for label, *_ in train_components + val_components:
                    if label not in ordered_labels:
                        ordered_labels.append(label)

                def _components_to_map(components):
                    return {
                        label: (raw, weighted, share)
                        for label, raw, weighted, share in components
                    }

                train_map = _components_to_map(train_components)
                val_map = _components_to_map(val_components)

                def _format_row(prefix_label, total_value, component_map, dominant_label, dominant_share):
                    def _format_share(value: float) -> str:
                        if value <= 0:
                            return "0%"
                        if value < 0.001:
                            return "<0.1%"
                        return f"{value:.1%}"

                    first_row_width = 4
                    continuation_row_width = 5
                    chunks = []
                    if ordered_labels:
                        chunks.append(ordered_labels[:first_row_width])
                        remaining_labels = ordered_labels[first_row_width:]
                        chunks.extend(
                            remaining_labels[index:index + continuation_row_width]
                            for index in range(0, len(remaining_labels), continuation_row_width)
                        )
                    rows = []
                    total_prefix = f"{prefix_label:<5} total={MetricsLogger._format_metric_value(total_value)}"
                    continuation_prefix = " " * len(total_prefix)
                    for chunk_index, labels_chunk in enumerate(chunks):
                        row = f"{prefix_label:<5}"
                        if chunk_index == 0:
                            row += total_prefix[len(f"{prefix_label:<5}"):]
                        else:
                            row += continuation_prefix[len(f"{prefix_label:<5}"):]
                        for label in labels_chunk:
                            if label in component_map:
                                _, weighted, share = component_map[label]
                                row += (
                                    f" | {label:>10} "
                                    f"{MetricsLogger._format_metric_value(weighted)} "
                                    f"[{_format_share(share)}]"
                                )
                            else:
                                row += f" | {label:>10} {'-':>9} [{' - '}]"
                        rows.append(row)
                    if not rows:
                        rows.append(total_prefix)
                    if dominant_label is not None:
                        rows[-1] += f" | dominant={dominant_label} [{_format_share(dominant_share)}]"
                    return rows

                logger.info("%s:", epoch_label)
                train_rows = _format_row("train", train_total, train_map, train_dominant, train_dominant_share)
                val_rows = _format_row("val", val_total, val_map, val_dominant, val_dominant_share)
                block_count = max(len(train_rows), len(val_rows))
                for block_index in range(block_count):
                    if block_index < len(train_rows):
                        logger.info("  %s", train_rows[block_index])
                    if block_index < len(val_rows):
                        logger.info("  %s", val_rows[block_index])


class GraphGeneratorEpochSnapshotCallback(pl.callbacks.Callback):
    """Persist a usable full graph-generator snapshot after each completed epoch."""

    def __init__(self, owner_graph_generator):
        self.owner_graph_generator = owner_graph_generator

    def on_validation_epoch_end(self, trainer, pl_module):
        if getattr(trainer, "sanity_checking", False):
            return
        if hasattr(trainer, "is_global_zero") and not bool(trainer.is_global_zero):
            return
        owner = self.owner_graph_generator
        model_name = getattr(owner, "model_name", None)
        if model_name is None:
            return
        from nodefield.utils.persistence import save_graph_generator

        epoch_label = int(getattr(trainer, "current_epoch", -1)) + 1
        loss_curves_pdf_interval = int(getattr(owner, "loss_curves_pdf_every_n_epochs", 10))
        save_loss_curves_pdf = (
            loss_curves_pdf_interval > 0
            and (epoch_label % loss_curves_pdf_interval) == 0
        )
        previous_fit_state = bool(getattr(owner, "is_fitted_", False))
        owner.is_fitted_ = True
        try:
            verbose_log(owner, f"epoch {epoch_label}: saving generator snapshot", level=2)
            snapshot_started_at = time.time()
            save_graph_generator(
                owner,
                model_name=model_name,
                model_dir=getattr(owner, "model_dir", None),
                log=False,
                save_loss_curves_pdf=save_loss_curves_pdf,
            )
            completed_at = time.time()
            epoch_started_at = getattr(pl_module, "_epoch_started_at", None)
            if epoch_started_at is not None:
                epoch_seconds = max(0.0, completed_at - float(epoch_started_at))
                setattr(pl_module, "_last_completed_epoch_seconds", epoch_seconds)
                verbose_log(
                    owner,
                    f"epoch {epoch_label}: completed epoch in {epoch_seconds:.2f}s",
                    level=2,
                )
            else:
                verbose_log(
                    owner,
                    f"epoch {epoch_label}: finished generator snapshot in {max(0.0, completed_at - snapshot_started_at):.2f}s",
                    level=2,
                )
        finally:
            owner.is_fitted_ = previous_fit_state


class GraphGeneratorTrainingSampleCallback(pl.callbacks.Callback):
    """Render direct-vs-ILP generation samples after selected validation epochs."""

    def __init__(
        self,
        owner_graph_generator,
        *,
        n_samples: int,
        every_n_epochs: int,
        output_path,
        plot_kwargs: Mapping | None = None,
        plot_fn: Callable | None = None,
    ):
        if int(n_samples) < 1:
            raise ValueError("sample_training_progress_n_samples must be >= 1.")
        if int(every_n_epochs) < 1:
            raise ValueError("sample_training_progress_every_n_epochs must be >= 1.")
        self.owner_graph_generator = owner_graph_generator
        self.n_samples = int(n_samples)
        self.every_n_epochs = int(every_n_epochs)
        self.output_path = Path(output_path)
        self.plot_kwargs = dict(plot_kwargs or {})
        self.plot_fn = plot_fn
        self.epoch_samples = []
        self.output_path.unlink(missing_ok=True)

    def _node_color(self, label):
        node_label_colors = self.plot_kwargs.get("node_label_colors")
        if node_label_colors is not None:
            if label in node_label_colors:
                return node_label_colors[label]
            label_key = str(label)
            if label_key in node_label_colors:
                return node_label_colors[label_key]
        cmap = self.plot_kwargs.get("cmap", "tab20")
        if isinstance(cmap, str):
            cmap = plt.get_cmap(cmap)
        light = float(self.plot_kwargs.get("light", 0.4))
        color_offset = int(self.plot_kwargs.get("color_offset", 200))
        hash_val = hashlib.md5(str(label).encode("utf-8")).hexdigest()
        normalized = ((int(hash_val, 16) + color_offset) % 1000) / 999.0
        base_color = cmap(normalized)
        lightened = tuple((1 - light) * base_color[i] + light for i in range(3))
        if len(base_color) == 4:
            lightened += (base_color[3],)
        return lightened

    def _graph_layout(self, graph):
        layout = self.plot_kwargs.get("layout", "kamada_kawai")
        if callable(layout):
            return layout(graph)
        if layout == "spring":
            return nx.spring_layout(graph)
        if layout == "circular":
            return nx.circular_layout(graph)
        if layout == "shell":
            return nx.shell_layout(graph)
        return nx.kamada_kawai_layout(graph)

    def _draw_graph(self, ax, graph, title):
        ax.axis("off")
        ax.set_title(str(title), fontsize=self.plot_kwargs.get("title_font_size", 9))
        if graph is None:
            ax.text(0.5, 0.5, "None", ha="center", va="center")
            return
        if graph.number_of_nodes() == 0:
            ax.text(0.5, 0.5, "empty", ha="center", va="center")
            return
        if self.plot_fn is not None:
            self._draw_graph_with_plot_fn(ax, graph, title)
            return
        pos = self._graph_layout(graph)
        labels = {
            node: str(attrs.get("label", ""))
            for node, attrs in graph.nodes(data=True)
        }
        node_colors = [
            self._node_color(attrs.get("label"))
            for _, attrs in graph.nodes(data=True)
        ]
        nx.draw_networkx_edges(
            graph,
            pos,
            width=self.plot_kwargs.get("edge_width", 2),
            ax=ax,
        )
        nx.draw_networkx_nodes(
            graph,
            pos,
            ax=ax,
            node_color=node_colors,
            edgecolors=self.plot_kwargs.get("node_edgecolors", "black"),
            linewidths=self.plot_kwargs.get("node_linewidths", 2),
            node_size=self.plot_kwargs.get("node_size", 300),
        )
        if self.plot_kwargs.get("show_label", True):
            nx.draw_networkx_labels(
                graph,
                pos,
                labels=labels,
                font_size=self.plot_kwargs.get("label_font_size", 8),
                ax=ax,
            )

    def _draw_graph_with_plot_fn(self, ax, graph, title):
        result = self._call_plot_fn(ax=ax, graph=graph, title=title)
        if result is None:
            return
        if hasattr(result, "savefig"):
            logger.warning(
                "Training sample plot function returned a matplotlib Figure; "
                "draw on the provided axis or return an image array instead."
            )
            return
        try:
            ax.imshow(result)
        except TypeError:
            logger.warning(
                "Training sample plot function returned unsupported image type %s.",
                type(result).__name__,
            )
            return
        ax.axis("off")

    def _call_plot_fn(self, *, ax, graph, title):
        signature = inspect.signature(self.plot_fn)
        parameters = signature.parameters
        accepts_kwargs = any(
            parameter.kind == inspect.Parameter.VAR_KEYWORD
            for parameter in parameters.values()
        )
        extra_kwargs = {
            key: value
            for key, value in self.plot_kwargs.items()
            if accepts_kwargs or key in parameters
        }
        call_kwargs = dict(extra_kwargs)
        if accepts_kwargs or "ax" in parameters:
            call_kwargs["ax"] = ax
        if accepts_kwargs or "graph" in parameters:
            call_kwargs["graph"] = graph
        if accepts_kwargs or "title" in parameters:
            call_kwargs["title"] = title
        positional_parameters = [
            parameter
            for parameter in parameters.values()
            if parameter.kind
            in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if positional_parameters and positional_parameters[0].name == "ax":
            return self.plot_fn(ax, graph, title=title, **extra_kwargs)
        if "graph" in parameters or accepts_kwargs:
            return self.plot_fn(**call_kwargs)
        positional_kwargs = dict(extra_kwargs)
        if accepts_kwargs or "ax" in parameters:
            positional_kwargs["ax"] = ax
        if accepts_kwargs or "title" in parameters:
            positional_kwargs["title"] = title
        return self.plot_fn(graph, **positional_kwargs)

    def _render_pdf_page(self, epoch_record, page_path: Path):
        variant_rows = (
            ("raw", epoch_record.get("raw", epoch_record.get("direct", []))),
            ("ILP", epoch_record.get("ilp", [])),
            ("oracle", epoch_record.get("oracle", [])),
        )
        n_rows = len(variant_rows)
        n_cols = max(1, self.n_samples)
        cell_size = self.plot_kwargs.get("cell_size", self.plot_kwargs.get("size", 3.0))
        try:
            size = float(cell_size)
        except (TypeError, ValueError):
            size = 3.0
        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(size * n_cols, size * n_rows),
            squeeze=False,
        )
        try:
            for row_idx, (mode_label, graphs) in enumerate(variant_rows):
                for col_idx in range(n_cols):
                    graph = graphs[col_idx] if col_idx < len(graphs) else None
                    title = f"epoch {epoch_record['epoch']} {mode_label} #{col_idx + 1}"
                    self._draw_graph(axes[row_idx, col_idx], graph, title)
            fig.tight_layout()
            with PdfPages(page_path) as pdf:
                pdf.savefig(fig, bbox_inches="tight")
        finally:
            plt.close(fig)

    def _append_pdf_page(self, page_path: Path):
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.output_path.exists() or self.output_path.stat().st_size == 0:
            os.replace(page_path, self.output_path)
            return
        try:
            from pypdf import PdfReader, PdfWriter
        except ModuleNotFoundError:
            logger.warning(
                "pypdf is unavailable; replacing training sample PDF with the latest page."
            )
            os.replace(page_path, self.output_path)
            return

        writer = PdfWriter()
        for source_path in (self.output_path, page_path):
            reader = PdfReader(str(source_path))
            for page in reader.pages:
                writer.add_page(page)
        with tempfile.NamedTemporaryFile(
            mode="wb",
            suffix=self.output_path.suffix,
            prefix=f".{self.output_path.stem}.",
            dir=self.output_path.parent,
            delete=False,
        ) as handle:
            merged_path = Path(handle.name)
            writer.write(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(merged_path, self.output_path)

    @staticmethod
    def _training_variants_to_legacy_rows(variants, n_samples):
        if not variants:
            return [], [], [None] * int(n_samples)
        if "raw" in variants or "ilp" in variants or "oracle" in variants:
            return (
                variants.get("raw", []),
                variants.get("ilp", []),
                variants.get("oracle", [None] * int(n_samples)),
            )
        effort_keys = sorted(
            (
                key
                for key in variants
                if isinstance(key, str) and key.startswith("effort_")
            ),
            key=lambda key: int(key.split("_", 1)[1]),
        )
        if not effort_keys:
            return [], [], [None] * int(n_samples)
        raw_key = "effort_0" if "effort_0" in variants else effort_keys[0]
        ilp_key = "effort_1" if "effort_1" in variants else effort_keys[min(1, len(effort_keys) - 1)]
        oracle_key = effort_keys[-1]
        return (
            variants.get(raw_key, []),
            variants.get(ilp_key, []),
            variants.get(oracle_key, [None] * int(n_samples)),
        )

    def _write_pdf_page(self, epoch_record):
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        page_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                suffix=self.output_path.suffix,
                prefix=f".{self.output_path.stem}.page.",
                dir=self.output_path.parent,
                delete=False,
            ) as handle:
                page_path = Path(handle.name)
            self._render_pdf_page(epoch_record, page_path)
            self._append_pdf_page(page_path)
        finally:
            if page_path is not None:
                page_path.unlink(missing_ok=True)

    def _sample_and_write_pdf_page(self, epoch_label: int):
        owner = self.owner_graph_generator
        previous_fit_state = bool(getattr(owner, "is_fitted_", False))
        owner.is_fitted_ = True
        try:
            verbose_log(
                owner,
                f"epoch {epoch_label}: sampling training progress graphs",
                level=1,
            )
            sample_conditions = getattr(owner, "_sample_conditions", None)
            predict_nodes = getattr(owner, "_predict_generated_nodes", None)
            decode_nodes = getattr(owner, "_decode_generated_nodes", None)
            decode_oracle = getattr(owner, "_decode_generated_nodes_with_oracle", None)
            can_decode_incrementally = all(
                callable(fn) for fn in (sample_conditions, predict_nodes, decode_nodes)
            )
            if can_decode_incrementally:
                sampled_conditioning = sample_conditions(self.n_samples)
                generated_nodes = predict_nodes(
                    sampled_conditioning,
                    sampling_mode="unguided",
                )
                raw_graphs = decode_nodes(
                    generated_nodes,
                    graph_conditioning=sampled_conditioning,
                    feasibility_oracle_candidates_per_attempt=0,
                    use_ilp_decoder=False,
                )
                ilp_graphs = decode_nodes(
                    generated_nodes,
                    graph_conditioning=sampled_conditioning,
                    feasibility_oracle_candidates_per_attempt=0,
                    use_ilp_decoder=True,
                )
                if getattr(owner, "feasibility_estimator", None) is None or not callable(decode_oracle):
                    oracle_graphs = [None] * self.n_samples
                else:
                    oracle_graphs = decode_oracle(
                        generated_nodes,
                        graph_conditioning=sampled_conditioning,
                    )
            else:
                sample = getattr(owner, "sample", None)
                if callable(sample):
                    try:
                        variants = sample(
                            n_samples=self.n_samples,
                            return_decode_stages=True,
                        )
                    except TypeError:
                        variants = None
                else:
                    variants = None
                variant_sampler = getattr(owner, "_sample_training_decode_variants", None)
                if variants is None and callable(variant_sampler):
                    variants = variant_sampler(self.n_samples)
                if variants is not None:
                    raw_graphs, ilp_graphs, oracle_graphs = self._training_variants_to_legacy_rows(
                        variants,
                        self.n_samples,
                    )
                else:
                    raw_graphs = owner.sample(
                        n_samples=self.n_samples,
                        apply_feasibility_filtering=False,
                        use_ilp_decoder=False,
                    )
                    ilp_graphs = owner.sample(
                        n_samples=self.n_samples,
                        apply_feasibility_filtering=False,
                        use_ilp_decoder=True,
                    )
                    oracle_graphs = [None] * self.n_samples
            epoch_record = {
                "epoch": epoch_label,
                "raw": list(raw_graphs),
                "ilp": list(ilp_graphs),
                "oracle": list(oracle_graphs),
            }
            self.epoch_samples.append({"epoch": epoch_label})
            self._write_pdf_page(epoch_record)
            verbose_log(
                owner,
                f"epoch {epoch_label}: appended training sample PDF page to {self.output_path}",
                level=1,
            )
        finally:
            owner.is_fitted_ = previous_fit_state

    def on_validation_epoch_end(self, trainer, pl_module):
        if getattr(trainer, "sanity_checking", False):
            return
        if hasattr(trainer, "is_global_zero") and not bool(trainer.is_global_zero):
            return
        epoch_label = int(getattr(trainer, "current_epoch", -1)) + 1
        if epoch_label < 1 or (epoch_label % self.every_n_epochs) != 0:
            return
        try:
            self._sample_and_write_pdf_page(epoch_label)
        except Exception as exc:
            logger.warning("Unable to render training sample PDF: %s", exc)


class GraphGeneratorBatchSnapshotCallback(pl.callbacks.Callback):
    """Persist a usable full graph-generator snapshot after each completed train batch."""

    def __init__(self, owner_graph_generator):
        self.owner_graph_generator = owner_graph_generator

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if getattr(trainer, "sanity_checking", False):
            return
        if hasattr(trainer, "is_global_zero") and not bool(trainer.is_global_zero):
            return
        owner = self.owner_graph_generator
        model_name = getattr(owner, "model_name", None)
        if model_name is None:
            return
        snapshot_every_n_batches = max(1, int(getattr(owner, "stream_snapshot_every_n_batches", 10)))
        if ((int(batch_idx) + 1) % snapshot_every_n_batches) != 0:
            return
        from nodefield.utils.persistence import save_graph_generator

        previous_fit_state = bool(getattr(owner, "is_fitted_", False))
        owner.is_fitted_ = True
        try:
            verbose_log(
                owner,
                f"epoch {int(getattr(trainer, 'current_epoch', -1)) + 1}: saving batch snapshot after batch {int(batch_idx) + 1}",
                level=2,
            )
            snapshot_started_at = time.time()
            save_graph_generator(
                owner,
                model_name=model_name,
                model_dir=getattr(owner, "model_dir", None),
                log=False,
                save_loss_curves_pdf=False,
            )
            verbose_log(
                owner,
                f"epoch {int(getattr(trainer, 'current_epoch', -1)) + 1}: finished batch snapshot in {max(0.0, time.time() - snapshot_started_at):.2f}s",
                level=2,
            )
        finally:
            owner.is_fitted_ = previous_fit_state


class GraphGeneratorBatchAndEpochSnapshotCallback(pl.callbacks.Callback):
    """Persist streaming snapshots on both batch cadence and validation epoch end."""

    def __init__(self, owner_graph_generator):
        self._batch_callback = GraphGeneratorBatchSnapshotCallback(owner_graph_generator)
        self._epoch_callback = GraphGeneratorEpochSnapshotCallback(owner_graph_generator)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self._batch_callback.on_train_batch_end(trainer, pl_module, outputs, batch, batch_idx)

    def on_validation_epoch_end(self, trainer, pl_module):
        self._epoch_callback.on_validation_epoch_end(trainer, pl_module)
