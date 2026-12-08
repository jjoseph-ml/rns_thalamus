import logging
import pymysql
from typing import List, Dict, Optional, Set
from web_v2.config import Config
from web_v2.repositories.base import PatientRepository

logger = logging.getLogger("web_v2.repository.mysql")

class MySQLPatientRepository(PatientRepository):
    _last_name_col: str | None = None  # cached after first schema probe

    def __init__(self):
        # Read-only configuration from central config
        self.host = Config.DB_HOST
        self.port = Config.DB_PORT
        self.database = Config.DB_NAME
        self.user = Config.DB_USER
        self.password = Config.DB_PASSWORD

    def _probe_last_name_col(self, cur) -> str:
        """Return the correct last_name column name, probing information_schema once per process."""
        if MySQLPatientRepository._last_name_col is not None:
            return MySQLPatientRepository._last_name_col
        cur.execute(
            """
            SELECT column_name
            FROM information_schema.columns
            WHERE table_schema = DATABASE()
              AND table_name = 'patients'
              AND column_name IN ('last_name', 'Last_name')
            """
        )
        cols = {r[0] for r in cur.fetchall()}
        result = "`Last_name`" if "Last_name" in cols and "last_name" not in cols else "last_name"
        MySQLPatientRepository._last_name_col = result
        return result

    def _get_connection(self):
        """Returns a connection to the patients database. Raises on failure."""
        return pymysql.connect(
            host=self.host,
            port=self.port,
            database=self.database,
            user=self.user,
            password=self.password,
            autocommit=False,  # Keep transaction boundaries clean, although we only run read-only queries
        )

    def list_patients(self, ids_with_data: Set[str]) -> List[Dict]:
        """
        Queries patient lists and localization info from the DB.
        Performs robust fallback for column name variance.
        """
        conn = self._get_connection()
        try:
            localization_col = None

            with conn.cursor() as cur:
                # 1. Probe patients table for last_name variant (cached after first call)
                last_name_col = self._probe_last_name_col(cur)

                # 2. Probe rns_implants table for localization column variants
                cur.execute(
                    """
                    SELECT column_name
                    FROM information_schema.columns
                    WHERE table_schema = DATABASE()
                      AND table_name = 'rns_implants'
                      AND column_name IN ('rns_group_hipp', 'hippocampus', 'rns_hip_thal', 'rns_group_neocortical')
                    """
                )
                implant_cols = {r[0] for r in cur.fetchall()}
                
                hipp_col = None
                if "rns_group_hipp" in implant_cols:
                    hipp_col = "rns_group_hipp"
                elif "hippocampus" in implant_cols:
                    hipp_col = "hippocampus"

                hip_thal_col = "rns_hip_thal" if "rns_hip_thal" in implant_cols else None
                neocortical_col = "rns_group_neocortical" if "rns_group_neocortical" in implant_cols else None

                # 3. Construct query dynamically based on database capabilities
                subqueries = []
                if hipp_col:
                    subqueries.append(f"""
                        (
                          SELECT ri2.{hipp_col}
                          FROM rns_implants ri2
                          WHERE ri2.patient_id = p.patient_id
                          ORDER BY ri2.rns_implant_id DESC
                          LIMIT 1
                        ) AS rns_group_hipp
                    """)
                else:
                    subqueries.append("NULL AS rns_group_hipp")

                if hip_thal_col:
                    subqueries.append(f"""
                        (
                          SELECT ri2.{hip_thal_col}
                          FROM rns_implants ri2
                          WHERE ri2.patient_id = p.patient_id
                          ORDER BY ri2.rns_implant_id DESC
                          LIMIT 1
                        ) AS rns_hip_thal
                    """)
                else:
                    subqueries.append("NULL AS rns_hip_thal")

                if neocortical_col:
                    subqueries.append(f"""
                        (
                          SELECT ri2.{neocortical_col}
                          FROM rns_implants ri2
                          WHERE ri2.patient_id = p.patient_id
                          ORDER BY ri2.rns_implant_id DESC
                          LIMIT 1
                        ) AS rns_group_neocortical
                    """)
                else:
                    subqueries.append("NULL AS rns_group_neocortical")

                subqueries_str = ",\n".join(subqueries)
                query = f"""
                    SELECT p.patient_id, p.first_name, p.middle_name, p.{last_name_col},
                           {subqueries_str}
                    FROM patients p
                    ORDER BY p.patient_id
                """
                
                cur.execute(query)
                rows = cur.fetchall()

            columns = ["patient_id", "first_name", "middle_name", "last_name", "rns_group_hipp", "rns_hip_thal", "rns_group_neocortical"]
            patients = []
            for row in rows:
                d = dict(zip(columns, row))
                d["has_data"] = (d["patient_id"] in ids_with_data) if d.get("patient_id") else False
                rns_group_hipp = d.get("rns_group_hipp")
                rns_hip_thal = d.get("rns_hip_thal")
                rns_group_neocortical = d.get("rns_group_neocortical")
                
                locs = []
                if rns_group_hipp in (True, 1, "1"):
                    locs.append("Hippocampal")
                if rns_hip_thal in (True, 1, "1"):
                    locs.append("Thalamic")
                if rns_group_neocortical in (True, 1, "1"):
                    locs.append("Neocortical")
                d["localization"] = " + ".join(locs) if locs else None
                patients.append(d)
            return patients

        except Exception as e:
            logger.error("Failed to list patients from database: %s", e)
            raise
        finally:
            conn.close()

    def get_patient_by_id(self, patient_id: str) -> Optional[Dict]:
        """Fetch a single patient record by patient_id. Returns None if not found."""
        conn = self._get_connection()
        try:
            with conn.cursor() as cur:
                last_name_col = self._probe_last_name_col(cur)
                cur.execute(
                    f"SELECT patient_id, first_name, middle_name, {last_name_col} FROM patients WHERE patient_id = %s",
                    (patient_id,),
                )
                row = cur.fetchone()
                
            if row is None:
                return None
                
            columns = ["patient_id", "first_name", "middle_name", "last_name"]
            return dict(zip(columns, row))
            
        except Exception as e:
            logger.error("Failed to fetch patient by id %s: %s", patient_id, e)
            raise
        finally:
            conn.close()
