import type { GroundTruth, VisualCategory } from '../src/types/benchmark.ts';

export interface IndependentSolution {
  answer: string;
  numericValue: number | null;
  answerType: GroundTruth['answerType'];
  solverMethod: string;
  resolvedTemplateId: string;
  ambiguities: string[];
}

function extractQuotedTokens(question: string): string[] {
  return Array.from(question.matchAll(/"([^"]+)"/g))
    .map((m) => m[1].trim())
    .filter(Boolean);
}

export function inferTemplateIdFromQuestion(
  category: VisualCategory,
  question: string,
  explicitTemplateId?: string,
): string {
  const base = (explicitTemplateId ?? '').replace(/_counterfactual$/, '').trim();
  if (
    base &&
    base !== 'v2' &&
    base !== 'migrated' &&
    base !== 'legacy_migrated_v1' &&
    base !== 'adversarial' &&
    base !== 'perturbed_inherit'
  ) {
    return base;
  }

  const q = question.toLowerCase();
  switch (category) {
    case 'charts_graphs':
      if (q.includes('rank') || q.includes('highest to lowest')) return 'chart_rank_order_v2';
      if (q.includes('overall trend') || (q.includes('overall') && q.includes('trend'))) {
        return 'chart_trend_direction_v2';
      }
      if (q.includes('exact value')) return 'chart_exact_value_v2';
      if (q.includes('highest value')) return 'chart_max_category_v2';
      if (q.includes('lowest value')) return 'chart_min_category_v2';
      if (q.includes('absolute difference')) return 'chart_pair_difference_v2';
      if (q.includes('largest margin') || q.includes('exceed')) return 'chart_series_margin_v2';
      if (q.includes('total sum')) return 'chart_series_sum_v2';
      return 'chart_max_category_v2';

    case 'tables_documents':
      if (q.includes('highest')) return 'table_max_throughput_v2';
      if (q.includes('lowest')) return 'table_conditional_lookup_v2';
      if (q.includes('absolute difference')) return 'table_row_diff_v2';
      if (q.includes('how many rows')) return 'table_conditional_count_v2';
      if (q.includes('total combined') || q.includes('summed across')) return 'table_column_total_v2';
      return 'table_cell_lookup_v2';

    case 'geometric_shapes':
      if (q.includes('colored geometric objects')) return 'geo_color_count_v2';
      if (q.includes('total number of geometric shapes')) return 'geo_total_count_v2';
      if (q.includes('largest geometric object')) return 'geo_largest_object_v2';
      if (q.includes('sum of polygon vertices')) return 'geo_vertex_sum_v2';
      return 'geo_shape_count_v2';

    case 'spatial_reasoning':
      if (q.includes('manhattan distance')) return 'spatial_manhattan_v2';
      if (q.includes('grid coordinates')) return 'spatial_coordinates_v2';
      if (q.includes('compass direction')) return 'spatial_direction_v2';
      if (q.includes('closest to the top edge')) return 'spatial_topmost_marker_v2';
      if (q.includes('shortest orthogonal path')) return 'spatial_bfs_path_v2';
      return 'spatial_manhattan_v2';

    case 'diagrams_flowcharts':
      if (q.includes('takes branch')) return 'dag_branch_routing_v2';
      if (q.includes('minimum total node cost')) return 'dag_shortest_path_v2';
      if (q.includes('incoming directed edges')) return 'dag_in_degree_v2';
      if (q.includes('highest individual cost')) return 'dag_bottleneck_node_v2';
      return 'dag_branch_routing_v2';
  }
}

function solveChartIndependently(
  sd: Record<string, unknown>,
  templateId: string,
  question: string,
): IndependentSolution {
  const categories = (sd.categories as string[]) ?? [];
  const series = (sd.series as Array<{ name: string; values: number[] }>) ?? [];
  const primary = series[0]?.values ?? [];
  const ambiguities: string[] = [];

  if (categories.length === 0 || primary.length !== categories.length) {
    return {
      answer: '',
      numericValue: null,
      answerType: 'categorical',
      solverMethod: 'Independent Chart Source Solver',
      resolvedTemplateId: templateId,
      ambiguities: ['Chart categories and primary series values are misaligned or empty.'],
    };
  }

  if (new Set(categories).size !== categories.length) {
    ambiguities.push('Duplicate category labels present in chart source data.');
  }

  const quoted = extractQuotedTokens(question);

  switch (templateId) {
    case 'chart_exact_value_v2': {
      const cat = quoted.find((t) => categories.includes(t)) ?? '';
      const idx = categories.indexOf(cat);
      if (idx === -1) {
        return {
          answer: '',
          numericValue: null,
          answerType: 'numeric',
          solverMethod: 'Independent Chart Cell Lookup',
          resolvedTemplateId: templateId,
          ambiguities: [...ambiguities, `Category "${cat || quoted[0] || ''}" not found in chart categories.`],
        };
      }
      const val = primary[idx];
      return {
        answer: String(val),
        numericValue: val,
        answerType: 'numeric',
        solverMethod: 'Independent Chart Cell Lookup',
        resolvedTemplateId: templateId,
        ambiguities,
      };
    }

    case 'chart_max_category_v2': {
      const maxVal = Math.max(...primary);
      const maxCount = primary.filter((v) => v === maxVal).length;
      if (maxCount > 1) {
        ambiguities.push(`Multiple categories tie for maximum value (${maxVal}).`);
      }
      const maxIdx = primary.indexOf(maxVal);
      return {
        answer: categories[maxIdx],
        numericValue: null,
        answerType: 'categorical',
        solverMethod: 'Independent Chart Argmax Solver',
        resolvedTemplateId: templateId,
        ambiguities,
      };
    }

    case 'chart_min_category_v2': {
      const minVal = Math.min(...primary);
      const minCount = primary.filter((v) => v === minVal).length;
      if (minCount > 1) {
        ambiguities.push(`Multiple categories tie for minimum value (${minVal}).`);
      }
      const minIdx = primary.indexOf(minVal);
      return {
        answer: categories[minIdx],
        numericValue: null,
        answerType: 'categorical',
        solverMethod: 'Independent Chart Argmin Solver',
        resolvedTemplateId: templateId,
        ambiguities,
      };
    }

    case 'chart_pair_difference_v2': {
      const matched = quoted.filter((t) => categories.includes(t));
      if (matched.length < 2) {
        return {
          answer: '',
          numericValue: null,
          answerType: 'numeric',
          solverMethod: 'Independent Chart Difference Solver',
          resolvedTemplateId: templateId,
          ambiguities: [...ambiguities, 'Could not resolve two distinct chart categories from question.'],
        };
      }
      const idxA = categories.indexOf(matched[0]);
      const idxB = categories.indexOf(matched[1]);
      if (idxA === idxB) {
        ambiguities.push('Pair difference question references the same category twice.');
      }
      const diff = Math.abs(primary[idxA] - primary[idxB]);
      return {
        answer: String(diff),
        numericValue: diff,
        answerType: 'numeric',
        solverMethod: 'Independent Chart Difference Solver',
        resolvedTemplateId: templateId,
        ambiguities,
      };
    }

    case 'chart_series_margin_v2': {
      if (series.length < 2 || series[1].values.length !== categories.length) {
        return {
          answer: '',
          numericValue: null,
          answerType: 'categorical',
          solverMethod: 'Independent Chart Dual-Series Margin Solver',
          resolvedTemplateId: templateId,
          ambiguities: [...ambiguities, 'Second series required for series margin question is missing.'],
        };
      }
      const margins = primary.map((v, i) => series[1].values[i] - v);
      const maxMargin = Math.max(...margins);
      const tieCount = margins.filter((m) => m === maxMargin).length;
      if (tieCount > 1) {
        ambiguities.push(`Multiple categories share maximum series margin (${maxMargin}).`);
      }
      const bestIdx = margins.indexOf(maxMargin);
      return {
        answer: categories[bestIdx],
        numericValue: null,
        answerType: 'categorical',
        solverMethod: 'Independent Chart Dual-Series Margin Solver',
        resolvedTemplateId: templateId,
        ambiguities,
      };
    }

    case 'chart_series_sum_v2': {
      const total = primary.reduce((acc, v) => acc + v, 0);
      return {
        answer: String(total),
        numericValue: total,
        answerType: 'numeric',
        solverMethod: 'Independent Chart Summation Solver',
        resolvedTemplateId: templateId,
        ambiguities,
      };
    }

    case 'chart_trend_direction_v2': {
      const inc = primary.every((v, i) => i === 0 || primary[i - 1] < v);
      const dec = primary.every((v, i) => i === 0 || primary[i - 1] > v);
      const ans = inc ? 'increasing' : dec ? 'decreasing' : 'mixed';
      return {
        answer: ans,
        numericValue: null,
        answerType: 'categorical',
        solverMethod: 'Independent Chart Monotonic Trend Solver',
        resolvedTemplateId: templateId,
        ambiguities,
      };
    }

    case 'chart_rank_order_v2': {
      if (new Set(primary).size !== primary.length) {
        ambiguities.push('Chart series contains tied values; strict descending ranking is ambiguous.');
      }
      const ranked = categories
        .map((cat, idx) => ({ cat, val: primary[idx] }))
        .sort((a, b) => b.val - a.val || a.cat.localeCompare(b.cat))
        .map((item) => item.cat);
      return {
        answer: ranked.join(', '),
        numericValue: null,
        answerType: 'categorical',
        solverMethod: 'Independent Chart Descending Rank Solver',
        resolvedTemplateId: templateId,
        ambiguities,
      };
    }

    default:
      return {
        answer: '',
        numericValue: null,
        answerType: 'categorical',
        solverMethod: 'Independent Chart Source Solver',
        resolvedTemplateId: templateId,
        ambiguities: [`Unsupported chart template "${templateId}".`],
      };
  }
}

function solveTableIndependently(
  sd: Record<string, unknown>,
  templateId: string,
  question: string,
): IndependentSolution {
  const rows =
    (sd.rows as Array<{
      module: string;
      region: string;
      latencyMs: number;
      accuracyPct: number;
      throughputRps: number;
      status: string;
    }>) ?? [];
  const ambiguities: string[] = [];

  if (rows.length === 0) {
    return {
      answer: '',
      numericValue: null,
      answerType: 'numeric',
      solverMethod: 'Independent Table Source Solver',
      resolvedTemplateId: templateId,
      ambiguities: ['Table has zero rows.'],
    };
  }

  if (new Set(rows.map((r) => r.module)).size !== rows.length) {
    ambiguities.push('Duplicate entity identifiers in table rows.');
  }

  const quoted = extractQuotedTokens(question);

  switch (templateId) {
    case 'table_cell_lookup_v2': {
      const row = rows.find((r) => quoted.includes(r.module));
      if (!row) {
        return {
          answer: '',
          numericValue: null,
          answerType: 'numeric',
          solverMethod: 'Independent Table Cell Lookup',
          resolvedTemplateId: templateId,
          ambiguities: [...ambiguities, 'Referenced table entity not found in rows.'],
        };
      }
      return {
        answer: String(row.latencyMs),
        numericValue: row.latencyMs,
        answerType: 'numeric',
        solverMethod: 'Independent Table Cell Lookup',
        resolvedTemplateId: templateId,
        ambiguities,
      };
    }

    case 'table_max_throughput_v2': {
      const maxVal = Math.max(...rows.map((r) => r.throughputRps));
      const ties = rows.filter((r) => r.throughputRps === maxVal);
      if (ties.length > 1) {
        ambiguities.push(`Multiple table rows tie for maximum column value (${maxVal}).`);
      }
      return {
        answer: ties[0].module,
        numericValue: null,
        answerType: 'categorical',
        solverMethod: 'Independent Table Argmax Solver',
        resolvedTemplateId: templateId,
        ambiguities,
      };
    }

    case 'table_conditional_lookup_v2': {
      const minLat = Math.min(...rows.map((r) => r.latencyMs));
      const ties = rows.filter((r) => r.latencyMs === minLat);
      if (ties.length > 1) {
        ambiguities.push(`Multiple table rows tie for minimum primary column value (${minLat}).`);
      }
      return {
        answer: String(ties[0].accuracyPct),
        numericValue: ties[0].accuracyPct,
        answerType: 'numeric',
        solverMethod: 'Independent Table Conditional Lookup Solver',
        resolvedTemplateId: templateId,
        ambiguities,
      };
    }

    case 'table_row_diff_v2': {
      const rowA = rows.find((r) => r.module === quoted[0]);
      const rowB = rows.find((r) => r.module === quoted[1]);
      if (!rowA || !rowB) {
        return {
          answer: '',
          numericValue: null,
          answerType: 'numeric',
          solverMethod: 'Independent Table Row Difference Solver',
          resolvedTemplateId: templateId,
          ambiguities: [...ambiguities, 'Could not find both referenced table entities.'],
        };
      }
      const diff = Math.abs(rowA.throughputRps - rowB.throughputRps);
      return {
        answer: String(diff),
        numericValue: diff,
        answerType: 'numeric',
        solverMethod: 'Independent Table Row Difference Solver',
        resolvedTemplateId: templateId,
        ambiguities,
      };
    }

    case 'table_conditional_count_v2': {
      const status = quoted[0] ?? '';
      if (!status) {
        ambiguities.push('Missing target status filter token in question.');
      }
      const cnt = rows.filter((r) => r.status === status).length;
      return {
        answer: String(cnt),
        numericValue: cnt,
        answerType: 'numeric',
        solverMethod: 'Independent Table Filter-Count Solver',
        resolvedTemplateId: templateId,
        ambiguities,
      };
    }

    case 'table_column_total_v2': {
      const total = rows.reduce((s, r) => s + r.throughputRps, 0);
      return {
        answer: String(total),
        numericValue: total,
        answerType: 'numeric',
        solverMethod: 'Independent Table Column Sum Solver',
        resolvedTemplateId: templateId,
        ambiguities,
      };
    }

    default:
      return {
        answer: '',
        numericValue: null,
        answerType: 'numeric',
        solverMethod: 'Independent Table Source Solver',
        resolvedTemplateId: templateId,
        ambiguities: [`Unsupported table template "${templateId}".`],
      };
  }
}

function solveGeometricIndependently(
  sd: Record<string, unknown>,
  templateId: string,
  question: string,
): IndependentSolution {
  const objects =
    (sd.objects as Array<{
      id: number;
      shape: string;
      colorName: string;
      r: number;
      sides?: number;
    }>) ?? [];
  const ambiguities: string[] = [];

  if (objects.length === 0) {
    return {
      answer: '',
      numericValue: null,
      answerType: 'numeric',
      solverMethod: 'Independent Geometric Scene Solver',
      resolvedTemplateId: templateId,
      ambiguities: ['Geometric scene contains zero objects.'],
    };
  }

  const shapeSideMap: Record<string, number> = {
    triangle: 3,
    square: 4,
    pentagon: 5,
    hexagon: 6,
    circle: 0,
  };

  switch (templateId) {
    case 'geo_shape_count_v2': {
      const m = question.toLowerCase().match(/\b(triangle|square|pentagon|hexagon|circle)s?\b/);
      const targetShape = m ? m[1] : '';
      if (!targetShape) {
        ambiguities.push('Could not identify target shape type in question.');
      }
      const cnt = objects.filter((o) => o.shape.toLowerCase() === targetShape).length;
      return {
        answer: String(cnt),
        numericValue: cnt,
        answerType: 'numeric',
        solverMethod: 'Independent Geometric Shape Counter',
        resolvedTemplateId: templateId,
        ambiguities,
      };
    }

    case 'geo_color_count_v2': {
      const m = question.toLowerCase().match(/\b(cyan|violet|amber|emerald|rose)-colored\b/);
      const targetColor = m ? m[1] : '';
      if (!targetColor) {
        ambiguities.push('Could not identify target color in question.');
      }
      const cnt = objects.filter((o) => o.colorName.toLowerCase() === targetColor).length;
      return {
        answer: String(cnt),
        numericValue: cnt,
        answerType: 'numeric',
        solverMethod: 'Independent Geometric Color Counter',
        resolvedTemplateId: templateId,
        ambiguities,
      };
    }

    case 'geo_total_count_v2':
      return {
        answer: String(objects.length),
        numericValue: objects.length,
        answerType: 'numeric',
        solverMethod: 'Independent Geometric Scene Cardinality Solver',
        resolvedTemplateId: templateId,
        ambiguities,
      };

    case 'geo_largest_object_v2': {
      const maxR = Math.max(...objects.map((o) => o.r));
      const ties = objects.filter((o) => o.r === maxR);
      if (ties.length > 1) {
        ambiguities.push(`Multiple geometric objects share maximum radius r=${maxR}.`);
      }
      const largest = ties[0];
      return {
        answer: `${largest.colorName} ${largest.shape}`,
        numericValue: null,
        answerType: 'composite',
        solverMethod: 'Independent Geometric Max-Radius Solver',
        resolvedTemplateId: templateId,
        ambiguities,
      };
    }

    case 'geo_vertex_sum_v2': {
      const sum = objects.reduce(
        (acc, o) => acc + (typeof o.sides === 'number' ? o.sides : shapeSideMap[o.shape.toLowerCase()] ?? 0),
        0,
      );
      return {
        answer: String(sum),
        numericValue: sum,
        answerType: 'numeric',
        solverMethod: 'Independent Geometric Vertex Sum Solver',
        resolvedTemplateId: templateId,
        ambiguities,
      };
    }

    default:
      return {
        answer: '',
        numericValue: null,
        answerType: 'numeric',
        solverMethod: 'Independent Geometric Scene Solver',
        resolvedTemplateId: templateId,
        ambiguities: [`Unsupported geometric template "${templateId}".`],
      };
  }
}

function solveSpatialIndependently(
  sd: Record<string, unknown>,
  templateId: string,
  question: string,
): IndependentSolution {
  const gridSize = Number(sd.gridSize ?? 0);
  const markers = (sd.markers as Array<{ label: string; col: number; row: number }>) ?? [];
  const obstacles = (sd.obstacles as Array<{ col: number; row: number }>) ?? [];
  const ambiguities: string[] = [];

  if (!Number.isInteger(gridSize) || gridSize < 3 || markers.length < 2) {
    return {
      answer: '',
      numericValue: null,
      answerType: 'numeric',
      solverMethod: 'Independent Spatial Grid Solver',
      resolvedTemplateId: templateId,
      ambiguities: ['Invalid spatial grid size or insufficient markers.'],
    };
  }

  const quoted = extractQuotedTokens(question).filter((t) => /^[A-Z0-9]+$/.test(t));

  switch (templateId) {
    case 'spatial_manhattan_v2': {
      const mA = markers.find((m) => m.label === quoted[0]) ?? markers[0];
      const mB = markers.find((m) => m.label === quoted[1]) ?? markers[1];
      const dist = Math.abs(mA.col - mB.col) + Math.abs(mA.row - mB.row);
      return {
        answer: String(dist),
        numericValue: dist,
        answerType: 'numeric',
        solverMethod: 'Independent Grid Manhattan Solver',
        resolvedTemplateId: templateId,
        ambiguities,
      };
    }

    case 'spatial_coordinates_v2': {
      const targetLabel = quoted.find((t) => markers.some((m) => m.label === t)) ?? markers[1].label;
      const marker = markers.find((m) => m.label === targetLabel);
      if (!marker) {
        return {
          answer: '',
          numericValue: null,
          answerType: 'coordinate',
          solverMethod: 'Independent Grid Coordinate Solver',
          resolvedTemplateId: templateId,
          ambiguities: [`Marker "${targetLabel}" not found on grid.`],
        };
      }
      return {
        answer: `(${marker.col + 1}, ${marker.row + 1})`,
        numericValue: null,
        answerType: 'coordinate',
        solverMethod: 'Independent Grid Coordinate Solver',
        resolvedTemplateId: templateId,
        ambiguities,
      };
    }

    case 'spatial_direction_v2': {
      const mA = markers.find((m) => m.label === quoted[0]) ?? markers[0];
      const mB = markers.find((m) => m.label === quoted[1]) ?? markers[1];
      const dx = mB.col - mA.col;
      const dy = mB.row - mA.row;
      const ns = dy < 0 ? 'North' : dy > 0 ? 'South' : '';
      const ew = dx > 0 ? 'East' : dx < 0 ? 'West' : '';
      const dir = `${ns}${ew ? (ns ? '-' : '') + ew : ''}` || 'Same';
      return {
        answer: dir,
        numericValue: null,
        answerType: 'categorical',
        solverMethod: 'Independent Grid Vector Compass Solver',
        resolvedTemplateId: templateId,
        ambiguities,
      };
    }

    case 'spatial_topmost_marker_v2': {
      const ordered = [...markers].sort((a, b) => a.row - b.row || a.col - b.col);
      return {
        answer: ordered[0].label,
        numericValue: null,
        answerType: 'categorical',
        solverMethod: 'Independent Grid Row-Order Solver',
        resolvedTemplateId: templateId,
        ambiguities,
      };
    }

    case 'spatial_bfs_path_v2': {
      const mA = markers.find((m) => m.label === quoted[0]) ?? markers[0];
      const mB = markers.find((m) => m.label === quoted[1]) ?? markers[1];
      const blocked = new Set(obstacles.map((o) => `${o.col},${o.row}`));
      const queue: Array<{ col: number; row: number; dist: number }> = [
        { col: mA.col, row: mA.row, dist: 0 },
      ];
      const seen = new Set<string>([`${mA.col},${mA.row}`]);
      const dirs = [
        [1, 0],
        [-1, 0],
        [0, 1],
        [0, -1],
      ];
      let found: number | null = null;
      while (queue.length > 0) {
        const cur = queue.shift()!;
        if (cur.col === mB.col && cur.row === mB.row) {
          found = cur.dist;
          break;
        }
        for (const [dc, dr] of dirs) {
          const nc = cur.col + dc;
          const nr = cur.row + dr;
          const key = `${nc},${nr}`;
          if (nc >= 0 && nc < gridSize && nr >= 0 && nr < gridSize && !blocked.has(key) && !seen.has(key)) {
            seen.add(key);
            queue.push({ col: nc, row: nr, dist: cur.dist + 1 });
          }
        }
      }
      if (found === null) {
        return {
          answer: '',
          numericValue: null,
          answerType: 'numeric',
          solverMethod: 'Independent Grid BFS Solver',
          resolvedTemplateId: templateId,
          ambiguities: [`No unblocked orthogonal path from ${mA.label} to ${mB.label}.`],
        };
      }
      return {
        answer: String(found),
        numericValue: found,
        answerType: 'numeric',
        solverMethod: 'Independent Grid BFS Solver',
        resolvedTemplateId: templateId,
        ambiguities,
      };
    }

    default:
      return {
        answer: '',
        numericValue: null,
        answerType: 'numeric',
        solverMethod: 'Independent Spatial Grid Solver',
        resolvedTemplateId: templateId,
        ambiguities: [`Unsupported spatial template "${templateId}".`],
      };
  }
}

function solveDiagramIndependently(
  sd: Record<string, unknown>,
  templateId: string,
  question: string,
): IndependentSolution {
  const nodes = (sd.nodes as Array<{ id: string; cost: number }>) ?? [];
  const edges = (sd.edges as Array<{ from: string; to: string; label: string }>) ?? [];
  const ambiguities: string[] = [];

  if (nodes.length < 2 || edges.length < 1) {
    return {
      answer: '',
      numericValue: null,
      answerType: 'categorical',
      solverMethod: 'Independent DAG Solver',
      resolvedTemplateId: templateId,
      ambiguities: ['Flowchart has insufficient nodes or edges.'],
    };
  }

  const quoted = extractQuotedTokens(question);

  switch (templateId) {
    case 'dag_branch_routing_v2': {
      const startId = quoted[0] ?? nodes[0].id;
      const branchLabel = quoted[1] ?? '';
      const matches = edges.filter((e) => e.from === startId && e.label === branchLabel);
      if (matches.length !== 1) {
        ambiguities.push(
          `Expected 1 outgoing edge from "${startId}" labeled "${branchLabel}", found ${matches.length}.`,
        );
      }
      return {
        answer: matches[0]?.to ?? '',
        numericValue: null,
        answerType: 'categorical',
        solverMethod: 'Independent DAG Edge Routing Solver',
        resolvedTemplateId: templateId,
        ambiguities,
      };
    }

    case 'dag_shortest_path_v2': {
      const startId = quoted[0] ?? nodes[0].id;
      const endId = quoted[1] ?? nodes[nodes.length - 1].id;
      const costMap = new Map(nodes.map((n) => [n.id, n.cost]));
      const bestCost = new Map<string, number>();
      const queue: Array<{ id: string; cost: number }> = [
        { id: startId, cost: costMap.get(startId) ?? 0 },
      ];
      bestCost.set(startId, costMap.get(startId) ?? 0);
      let safety = 0;
      while (queue.length > 0 && safety < 500) {
        safety++;
        const cur = queue.shift()!;
        for (const edge of edges.filter((e) => e.from === cur.id)) {
          const nextCost = cur.cost + (costMap.get(edge.to) ?? 0);
          const prev = bestCost.get(edge.to);
          if (prev === undefined || nextCost < prev) {
            bestCost.set(edge.to, nextCost);
            queue.push({ id: edge.to, cost: nextCost });
          }
        }
      }
      const minCost = bestCost.get(endId);
      if (minCost === undefined) {
        return {
          answer: '',
          numericValue: null,
          answerType: 'numeric',
          solverMethod: 'Independent DAG Shortest-Path Solver',
          resolvedTemplateId: templateId,
          ambiguities: [`No directed path from "${startId}" to "${endId}".`],
        };
      }
      return {
        answer: String(minCost),
        numericValue: minCost,
        answerType: 'numeric',
        solverMethod: 'Independent DAG Shortest-Path Solver',
        resolvedTemplateId: templateId,
        ambiguities,
      };
    }

    case 'dag_in_degree_v2': {
      const targetId = quoted.find((t) => nodes.some((n) => n.id === t)) ?? '';
      if (!targetId) {
        ambiguities.push('Target flowchart node not found in diagram nodes.');
      }
      const inDeg = edges.filter((e) => e.to === targetId).length;
      return {
        answer: String(inDeg),
        numericValue: inDeg,
        answerType: 'numeric',
        solverMethod: 'Independent DAG In-Degree Counter',
        resolvedTemplateId: templateId,
        ambiguities,
      };
    }

    case 'dag_bottleneck_node_v2': {
      const maxCost = Math.max(...nodes.map((n) => n.cost));
      const ties = nodes.filter((n) => n.cost === maxCost);
      if (ties.length > 1) {
        ambiguities.push(`Multiple nodes share maximum cost (${maxCost}).`);
      }
      return {
        answer: ties[0].id,
        numericValue: null,
        answerType: 'categorical',
        solverMethod: 'Independent DAG Bottleneck Solver',
        resolvedTemplateId: templateId,
        ambiguities,
      };
    }

    default:
      return {
        answer: '',
        numericValue: null,
        answerType: 'categorical',
        solverMethod: 'Independent DAG Solver',
        resolvedTemplateId: templateId,
        ambiguities: [`Unsupported flowchart template "${templateId}".`],
      };
  }
}

export function solveTaskIndependently(params: {
  category: VisualCategory;
  structuredData: Record<string, unknown>;
  questionTemplateId?: string;
  question: string;
}): IndependentSolution {
  const resolvedTemplateId = inferTemplateIdFromQuestion(
    params.category,
    params.question,
    params.questionTemplateId,
  );

  switch (params.category) {
    case 'charts_graphs':
      return solveChartIndependently(params.structuredData, resolvedTemplateId, params.question);
    case 'tables_documents':
      return solveTableIndependently(params.structuredData, resolvedTemplateId, params.question);
    case 'geometric_shapes':
      return solveGeometricIndependently(params.structuredData, resolvedTemplateId, params.question);
    case 'spatial_reasoning':
      return solveSpatialIndependently(params.structuredData, resolvedTemplateId, params.question);
    case 'diagrams_flowcharts':
      return solveDiagramIndependently(params.structuredData, resolvedTemplateId, params.question);
  }
}
