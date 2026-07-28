from ocrd import Processor
from ocrd.processor.base import OcrdPageResult
from ocrd_models.ocrd_page import (
    OcrdPage as PcGtsType, PageType, RolesType, TableRegionType, TextRegionType, TextLineType,
    CoordsType, TableCellRoleType
)
import numpy as np
from sklearn.neighbors import NearestNeighbors
from shapely.geometry import Polygon, Point, box
from .helpers import poly_from_coords, coords_to_str, str_to_coords, get_bounds, calculate_centroid
from collections import defaultdict
from typing import Any, Dict, List, Tuple


class OcrdTableRecognizer(Processor):
    max_workers = 1

    @property
    def executable(self) -> str:
        return "ocrd-table-recognizer"

    def setup(self):
        self.params = dict(self.parameter or {})

    def process_page_pcgts(self, *input_pcgts: PcGtsType, page_id: str | None = None) -> OcrdPageResult:
        """
        input_pcgts[0]: PageXML with columns
        input_pcgts[1]: PageXML with textlines
        Return a new PageXML
        """

        assert len(input_pcgts) == 2, "Expect exactly 2 input PageXML files (columns, lines)"
        cols_doc, lines_doc = input_pcgts

        output_doc: PcGtsType = recognize_tables(cols_doc, lines_doc, self.params, page_id=page_id or "")

        return OcrdPageResult(pcgts=output_doc)
    

# See https://medium.com/@conniezhou678/mastering-dara-algorithm-part-28-understanding-union-find-in-python-155da9e04ccb
class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, x: int, y: int) -> None:
        px, py = self.find(x), self.find(y)
        if px == py:
            return
        if self.rank[px] < self.rank[py]:
            px, py = py, px
        self.parent[py] = px
        if self.rank[px] == self.rank[py]:
            self.rank[px] += 1

    def get_components(self) -> Dict[int, List[int]]:
        components = defaultdict(list)
        for i in range(len(self.parent)):
            components[self.find(i)].append(i)
        return dict(components)

def get_columns(
        tbl_in_cols: TableRegionType | None,
        tbl_poly: Polygon
) -> List[TextRegionType]:
    """
    Collect TextRegion elements with custom attribute 'column' representing columns.
    """

    col_regions: List[Tuple[float, float]] = []

    if tbl_in_cols is not None:
        min_column_width = 50  # TODO: Make dynamic
        for child in tbl_in_cols.get_TextRegion() or []:
            if isinstance(child, TextRegionType):
                # cust = (child.get_custom() or "").lower()
                cust = (child.get_custom() or child.get_type() or "").lower()
                if "column" in cust:
                    cpoly = poly_from_coords(child.get_Coords())
                    inter = cpoly.intersection(tbl_poly)
                    if not inter.is_empty and inter.area > 0:
                        # Check for width
                        min_x, _, max_x, _ = inter.bounds
                        column_width = max_x - min_x
                        if column_width > min_column_width:
                            col_regions.append(child)
                    else:
                        pass
                        # print("No intersection between column and table")
                else:
                    pass
                    # print(f"'column' is not found in custom attributes, instead it is {cust}")

    return col_regions


def sort_columns_left_to_right(columns: List[TextRegionType]) -> List[TextRegionType]:
    """
    Sort columns from left to right based on the minimum x-position.
    """

    def get_min_x(column: TextRegionType) -> float:
        coords = column.get_Coords()
        if coords is None or not coords.get_points():
            return float('inf')
        try:
            points = str_to_coords(coords.get_points())
            return min(point[0] for point in points)
        except Exception:
            return float('inf')

    return sorted(columns, key=get_min_x)


def allocate_lines_to_columns(columns: List[TextRegionType], textlines: List[TextLineType]) -> Dict[str, Tuple[TextRegionType, List[TextLineType]]]:
    """
    Allocate TextLine elements to existing TextRegion elements representing columns.
    """

    columns = sort_columns_left_to_right(columns)
    column_to_textlines = {column.id: (column, []) for column in columns}

    for column in columns:
        column_coords = column.get_Coords()
        if column_coords is None or not column_coords.get_points():
            continue

        try:
            column_points = str_to_coords(column_coords.get_points())
            column_polygon = Polygon(column_points)
        except Exception:
            continue

        for textline in textlines:
            textline_coords = textline.get_Coords()
            if textline_coords is None or not textline_coords.get_points():
                continue
            
            # Check if the centroid of a TextLine falls within a column region.
            try:
                textline_points = str_to_coords(textline_coords.get_points())
                textline_polygon = Polygon(textline_points)
                textline_centroid = Point(textline_polygon.centroid.x, textline_polygon.centroid.y)

                if column_polygon.contains(textline_centroid):
                    column_to_textlines[column.id][1].append(textline)
            except Exception:
                # print("Couldn't detect the centroid of a textline")
                continue

    # Sort TexLines top to bottom
    for column_id in column_to_textlines:
        column, textlines = column_to_textlines[column_id]
        textlines.sort(key=lambda tl: min(point[1] for point in str_to_coords(tl.get_Coords().get_points())))
        column_to_textlines[column_id] = (column, textlines)

    return column_to_textlines


def allocate_header_to_columns(columns: List[TextRegionType], header: TextRegionType, textlines: List[TextLineType]) -> Tuple[Dict[str, Tuple[TextRegionType, List[TextLineType]]], List[TextLineType]]:
    """
    Allocate header textlines to columns, identifying spanning textlines.
    Returns (column_to_textlines, spanning_textlines).
    """

    # TODO: Textlines are not included in the final header cells as columns don't reach into the header
    # Currently, each header cell contains every TextLine that is within the specific column
    # 2026-05-07: Got solved, but needs testing...

    columns = sort_columns_left_to_right(columns)

    column_to_textlines: Dict[str, Tuple[TextRegionType, List[TextLineType]]] = {
        col.id: (col, []) for col in columns
    }

    # Compute horizontal bounds of each column
    column_x_bounds: Dict[str, Tuple[float, float]] = {}
    for col in columns:
        col_coords = col.get_Coords()
        if col_coords is None or not col_coords.get_points():
            raise ValueError(f"Column {col.id} has no valid coordinates")
        pts = str_to_coords(col_coords.get_points())
        xs = [p[0] for p in pts]
        column_x_bounds[col.id] = (min(xs), max(xs))

    # Calculate header bounds
    hdr_coords = header.get_Coords()
    if hdr_coords is None or not hdr_coords.get_points():
        # print("Header coordinates are not valid")
        return column_to_textlines, []

    header_polygon = Polygon(str_to_coords(hdr_coords.get_points()))

    spanning_textlines: List[TextLineType] = []

    for textline in textlines:
        textline_coords = textline.get_Coords()
        if textline_coords is None or not textline_coords.get_points():
            # print("Textline has no coords")
            continue
        textline_polygon = Polygon(str_to_coords(textline_coords.get_points()))
        textline_centroid = textline_polygon.centroid
        # This fixed missing TextLine elements in the header
        if not header_polygon.contains(textline_centroid):
            # print("Textline polygon is not contained in header")
            continue

        textline_x_min, _, textline_x_max, _ = get_bounds(textline)
        textline_width = textline_x_max - textline_x_min

        overlapping_columns: List[str] = []
        for col_id, (col_x_min, col_x_max) in column_x_bounds.items():
            overlap_len = max(0.0, min(textline_x_max, col_x_max) - max(textline_x_min, col_x_min))
            # Keep the column, if the overlap covers 50% of the line width.
            # TODO: maybe too strict
            if overlap_len >= 0.3 * textline_width:
                overlapping_columns.append(col_id)

        if len(overlapping_columns) == 1:
            col_id = overlapping_columns[0]
            col_obj, current = column_to_textlines[col_id]
            column_to_textlines[col_id] = (col_obj, current + [textline])
        elif len(overlapping_columns) > 1:
            # TODO: Handle spanning TextLine elements in a better way
            textline.custom = 'spanning'
            # Create a new attribute in order to set the span when createn the TextRegion elements
            textline.spanning_column_ids = overlapping_columns
            spanning_textlines.append(textline)

    for col_id, (col_obj, textline_list) in column_to_textlines.items():
        # Sort TextLine elements from top to bottom
        textline_list.sort(key=lambda t: min(p[1] for p in str_to_coords(t.get_Coords().get_points())))
        column_to_textlines[col_id] = (col_obj, textline_list)

    return column_to_textlines, spanning_textlines

def build_graph_via_knn(columns_to_textlines: Dict[str, Tuple[TextRegionType, List[TextLineType]]], k: int = 3) -> List[Tuple[float, List[int], List[TextLineType]]]:
    """
    Use KNN and UnionFind to rebuild the table structure.
    """
        
    textline_data = []
    textline_indices = {}
    index_to_textline = {}
    index = 0

    all_textlines = []
    for column_id, (column, textlines) in columns_to_textlines.items():
        for textline in textlines:
            all_textlines.extend(textlines)
            try:
                centroid = calculate_centroid(textline)
                textline_data.append((centroid[1], textline.id))
                textline_indices[textline.id] = index
                index_to_textline[index] = textline
                index += 1
            except ValueError:
                # print("Couldn't compute centroid for textline")
                continue
    
    rows = []
    # TODO: Handle cases that contain only one or no TextLine elements
    if len(all_textlines) < 2:
        # Return empty rows
        return rows

    y_coords = np.array([data[0] for data in textline_data])
    n = len(textline_data)

    k = min(k, n)
    print(f"k is: {k}")

    # The vertical distance between TextLine coords is used as metric
    dist_matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            dist_matrix[i, j] = abs(y_coords[i] - y_coords[j])

    knn = NearestNeighbors(n_neighbors=k, metric='precomputed')
    knn.fit(dist_matrix)
    _, indices = knn.kneighbors(dist_matrix)

    uf = UnionFind(n)
    for i in range(n):
        for j in indices[i]:
            if i != j:
                uf.union(i, j)

    components = uf.get_components()
    
    for component_id, component_indices in components.items():
        textlines = [index_to_textline[i] for i in component_indices]
        avg_y = np.mean([y_coords[i] for i in component_indices])
        rows.append((avg_y, component_indices, textlines))

    rows.sort(key=lambda x: x[0])
    return rows


def _get_overlap(row1_min: float, row1_max: float, row2_min: float, row2_max: float) -> float:
    """
    Compute the overlap of two rows using shapely.
    """
    # See https://stackoverflow.com/a/16691908/1035322
    inter_len = max(0, min(row1_max, row2_max) - max(row1_min, row2_min))

    # Lengths of the two intervals
    len_a = row1_max - row1_min
    len_b = row2_max - row2_min

    if len_a == 0 or len_b == 0:
        return 0.0

    # Fraction of the smaller interval
    return inter_len / min(len_a, len_b)


def _merge_overlapping_rows(rows: List[Dict[str, Any]], overlap_threshold: float = 0.80) -> List[Dict[str, Any]]:
    """
    Postprocessing step to merge overlapping rows.
    """

    if not rows:
        return []

    merged_rows = []

    # print(f"Trying to merge {len(rows)} rows ...")

    for cur in rows:
        if not merged_rows:
            merged_rows.append(cur)
            continue

        prev = merged_rows[-1]

        # Compute the overlap.
        overlap = _get_overlap(prev['y_min_row'], prev['y_max_row'],
                               cur['y_min_row'], cur['y_max_row'])
        
        # print(f"Overlap is {overlap}")

        if overlap >= overlap_threshold:
            # print("Merge")
            new_y_min = min(prev['y_min_row'], cur['y_min_row'])
            new_y_max = max(prev['y_max_row'], cur['y_max_row'])

            new_textlines = prev['textlines'] + cur['textlines']

            new_avg_y = (prev['avg_y'] + cur['avg_y']) / 2.0

            merged_rows[-1] = {
                'avg_y'    : new_avg_y,
                'y_min_row': new_y_min,
                'y_max_row': new_y_max,
                'textlines': new_textlines
            }
        else:
            merged_rows.append(cur)

    # print(f"{len(merged_rows)} are left")

    return merged_rows


def build_table(columns_to_textlines: Dict[str, Tuple[TextRegionType, List[TextLineType]]],
               rows: List[Tuple[float, List[int], List[TextLineType]]], overlap_threshold: float = 0.70):
    """
    Build the final table structure containing TextLine elements wihtin cells as well as row boundaries.
    """

    if not rows:
        # print("No rows found for table reconstruction")
        return []
    
    rows_boundaries = []
    for row in rows:
        avg_y, _, textlines = row
        y_mins = []
        y_maxs = []

        for textline in textlines:
            x_min, y_min, x_max, y_max = get_bounds(textline)
            y_mins.append(y_min)
            y_maxs.append(y_max)

        scaled_height = (max(y_maxs) - min(y_mins)) * 0.85  # Shrink the cell height
        y_min_row = avg_y - scaled_height / 2.0
        y_max_row = avg_y + scaled_height / 2.0

        # Set the y-boundaries according to the maximum values of TextLine elements.
        rows_boundaries.append({
            'avg_y': avg_y,
            'y_min_row': y_min_row,
            'y_max_row': y_max_row,
            'textlines': textlines
        })

    rows_boundaries = _merge_overlapping_rows(rows_boundaries, overlap_threshold=overlap_threshold)

    # Map TextLine elements to columns.
    textline_to_column = {}
    for column_id, (column, textlines) in columns_to_textlines.items():
        for textline in textlines:
            textline_to_column[textline.id] = column_id

    table_structure = []
    for row_idx, row_boundary in enumerate(rows_boundaries):
        # For each row, associate TextLine elements to their respective column.
        row_cells = []
        grouped_textlines = defaultdict(list)

        for textline in row_boundary['textlines']:
            if textline.id in textline_to_column:
                column_id = textline_to_column[textline.id]
                grouped_textlines[column_id].append(textline)

        col_idx = 0
        for column_id, (column, _) in columns_to_textlines.items():
            column_coords = column.get_Coords()
            if column_coords is None or not column_coords.get_points():
                raise ValueError(f"Column {column_id} has no valid coordinates")

            column_points = str_to_coords(column_coords.get_points())
            column_polygon = Polygon(column_points)
            x1_c, y1_c, x2_c, y2_c = column_polygon.bounds

            # Add TextLine elements to the cell or create an empty cell. 
            if column_id in grouped_textlines:
                textlines_in_cell = grouped_textlines[column_id]
                textlines_in_cell.sort(key=lambda tl: calculate_centroid(tl)[1])

                cell_textlines = []
                for textline in textlines_in_cell:
                    x_min, y_min, x_max, y_max = get_bounds(textline)
                    cell_textlines.append({
                        'textline': textline,
                        'x_min': x_min,
                        'y_min': y_min,
                        'x_max': x_max,
                        'y_max': y_max
                    })

                row_cells.append({
                    'column_id': column_id,
                    'column_index': col_idx,
                    'row_index': row_idx,
                    'x_min_column': x1_c,
                    'x_max_column': x2_c,
                    'textlines': cell_textlines
                })
                col_idx += 1
            else:
                row_cells.append({
                    'column_id': column_id,
                    'column_index': col_idx,
                    'row_index': row_idx,
                    'x_min_column': x1_c,
                    'x_max_column': x2_c,
                    'textlines': []
                })
                col_idx += 1

        # Add row information to the final table structure.
        table_structure.append({
            'row_boundary': {
                'avg_y': row_boundary['avg_y'],
                'y_min_row': row_boundary['y_min_row'],
                'y_max_row': row_boundary['y_max_row'],
            },
            'cells': row_cells
        })

    return table_structure


def recognize_tables(cols_doc: PcGtsType,
                    lines_doc: PcGtsType,
                    params: dict,
                    page_id: str) -> PcGtsType:
    k = int(params.get("k", 0))

    page_cols: PageType = cols_doc.get_Page()
    out_doc = lines_doc 
    out_page = out_doc.get_Page()

    tables = out_page.get_TableRegion() or []
    if not tables:
        print(f"{page_id}: No tables found")
        return out_doc

    for tbl in tables:
        tbl_id = getattr(tbl, "id", "tbl")
        tbl_poly = poly_from_coords(tbl.get_Coords())
        print(f"{page_id}: Processing table {tbl_id}")

        tbl_in_cols = None
        for col_tbl in page_cols.get_TableRegion() or []:
            if col_tbl.id == tbl_id:
                tbl_in_cols = col_tbl
                break
        if not tbl_in_cols:
            print(f"{page_id}: No corresponding table found in columns xml document")
            continue

        columns = get_columns(tbl_in_cols, tbl_poly)
        if not columns:
            print(f"{page_id}: No columns found in table")
            continue

        columns = sort_columns_left_to_right(columns)

        all_textlines: List[TextLineType] = []
        for region in tbl.get_TextRegion() or []:
            all_textlines.extend(region.get_TextLine() or [])
        if not all_textlines:
            print(f"{page_id}: No textlines found in table")
            continue
        
        # Header has type set to "header"
        header = None
        for region in tbl_in_cols.get_TextRegion():
            if (region.get_custom() or region.get_type() or "").lower() == "header":
                header = region
                # print("Header has been found")
                break
        
        # It's neccessary to distinguish header and body textlines, as header doesn't include any columns.
        header_textlines: List[TextLineType] = []
        body_textlines:   List[TextLineType] = []

        if header:
            header_coords = header.get_Coords()
            if not header_coords or not header_coords.get_points():
                # print(f"{page_id}: Header has no valid coordinates")
                continue
            
            header_polygon = Polygon(str_to_coords(header_coords.get_points()))

            # TODO: Set header width to the width of the table
            # Get left and right columns and adapt the header poly as well as coords, but keep the top and bottom coords.
            tbl_x_min, tbl_y_min, tbl_x_max, tbl_y_max = tbl_poly.bounds
            hdr_x_min, hdr_y_min, hdr_x_max, hdr_y_max = header_polygon.bounds
            
            new_header_coords = CoordsType()
            new_header_coords.set_points(coords_to_str([
                (tbl_x_min, hdr_y_min),
                (tbl_x_max, hdr_y_min),
                (tbl_x_max, hdr_y_max),
                (tbl_x_min, hdr_y_max)
            ]))
            header.set_Coords(new_header_coords)
            header_polygon = Polygon(str_to_coords(new_header_coords.get_points()))

            # header_polygon = Polygon(str_to_coords(header_coords.get_points()))

            # Separate header and body textlines
            for textline in all_textlines:
                textline_coords = textline.get_Coords()
                if not textline_coords or not textline_coords.get_points():
                    continue
                textline_poly = Polygon(str_to_coords(textline_coords.get_points()))
                textline_centroid = textline_poly.centroid
                # TODO: Check for 'contains' was too harsh
                if header_polygon.contains(textline_centroid):
                    header_textlines.append(textline)
                else:
                    body_textlines.append(textline)

            y_min_header, y_max_header = header_polygon.bounds[1], header_polygon.bounds[3]
        else:
            body_textlines = all_textlines
            y_min_header = y_max_header = None

        if header:
            header_columns, spanning_textlines = allocate_header_to_columns(
                columns, header, header_textlines)
        else:
            header_columns, spanning_textlines = {}, []

        body_columns = allocate_lines_to_columns(columns, body_textlines)

        rows = build_graph_via_knn(body_columns, k)
        table_structure = build_table(body_columns, rows)

        tbl.set_TextRegion([])

        text_region_idx = 0
        if header:
            # Get the column order so the indices are correct
            sorted_cols = sort_columns_left_to_right(columns)
            column_order = [c.id for c in sorted_cols]
            row_idx = 0

            for col_idx, col_id in enumerate(column_order):
                column, header_textlines = header_columns.get(col_id, (None, []))

                text_region = TextRegionType()
                text_region.id = f"{tbl_id}_region_{text_region_idx:04d}_TextRegion"

                role = RolesType(TableCellRole=TableCellRoleType(
                    rowIndex=row_idx,
                    columnIndex=col_idx
                ))
                text_region.set_Roles(role)

                # Set TextRegion bounds using column as well as header bounds
                if column and column.get_Coords():
                    col_pts = str_to_coords(column.get_Coords().get_points())
                    x_min = min(p[0] for p in col_pts)
                    x_max = max(p[0] for p in col_pts)

                    coords = CoordsType()
                    coords.set_points(coords_to_str([
                        (x_min, y_min_header),
                        (x_max, y_min_header),
                        (x_max, y_max_header),
                        (x_min, y_max_header)
                    ]))
                    text_region.set_Coords(coords)

                # Associate TextLine elements with the specific header cell
                for textline in header_textlines:
                    new_textline = TextLineType()
                    new_textline.id = textline.id
                    new_textline.set_Coords(textline.get_Coords())
                    text_region.add_TextLine(new_textline)

                tbl.add_TextRegion(text_region)
                text_region_idx += 1

            # Spanning header lines
            spanning_col_idx = len(column_order)
            # print(f"Found {len(spanning_textlines)} spanning header lines")
            for textline in spanning_textlines:
                # This attribute has been set beforehand
                if not hasattr(textline, "spanning_column_ids"):
                    continue

                # Horizontal bounds that cover all spanned columns
                x_mins, x_maxs = [], []
                for col_id in textline.spanning_column_ids:
                    # Columns are stored in the body columns
                    col_element = body_columns[col_id][0]
                    col_points = str_to_coords(col_element.get_Coords().get_points())
                    x_mins.append(min(p[0] for p in col_points))
                    x_maxs.append(max(p[0] for p in col_points))

                x_min = min(x_mins)
                x_max = max(x_maxs)

                text_region = TextRegionType()
                text_region.id = f"{tbl_id}_region_{text_region_idx:04d}_TextRegion"

                role = RolesType(TableCellRole=TableCellRoleType(
                    rowIndex=row_idx,
                    columnIndex=spanning_col_idx,
                    colSpan=len(textline.spanning_column_ids)
                ))
                text_region.set_Roles(role)

                coords = CoordsType()
                coords.set_points(coords_to_str([
                    (x_min, y_min_header),
                    (x_max, y_min_header),
                    (x_max, y_max_header),
                    (x_min, y_max_header)
                ]))
                text_region.set_Coords(coords)

                new_textline = TextLineType()
                new_textline.id = textline.id
                new_textline.set_Coords(textline.get_Coords())
                text_region.add_TextLine(new_textline)

                tbl.add_TextRegion(text_region)

                spanning_col_idx += len(textline.spanning_column_ids)
                text_region_idx += 1

        # Non header rows
        for row_info in table_structure:
            y_min_row = row_info['row_boundary']['y_min_row']
            y_max_row = row_info['row_boundary']['y_max_row']

            for cell in row_info['cells']:
                column_idx = cell['column_index']
                x_min_column = cell['x_min_column']
                x_max_column = cell['x_max_column']

                # Increase the row index if a header is present
                row_idx = cell['row_index'] + (1 if header else 0)

                role = RolesType(TableCellRole=TableCellRoleType(
                    rowIndex=row_idx,
                    columnIndex=column_idx,
                ))

                text_region = TextRegionType()
                text_region.id = f"{tbl_id}_region_{text_region_idx:04d}_TextRegion"
                text_region.set_Roles(role)

                coords = CoordsType()
                coords.set_points(coords_to_str([
                    (x_min_column, y_min_row),
                    (x_max_column, y_min_row),
                    (x_max_column, y_max_row),
                    (x_min_column, y_max_row)
                ]))
                text_region.set_Coords(coords)

                # Add TextLine elements
                for textline_info in cell['textlines']:
                    textline = textline_info['textline']
                    new_textline = TextLineType()
                    new_textline.id = textline.id
                    new_textline.set_Coords(textline.get_Coords())
                    text_region.add_TextLine(new_textline)

                tbl.add_TextRegion(text_region)
                text_region_idx += 1

    return out_doc