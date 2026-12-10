import asyncio
import websockets
import json
import sqlite3
import time

DB_PATH = "data/battery_telemetry.db"


async def simulate_car_telemetry():
    uri = "ws://localhost:8000/ws/telemetry"

    # SQLite'dan veriyi al
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT timestamp, current_a FROM telemetry ORDER BY timestamp ASC")
    rows = cursor.fetchall()
    conn.close()

    print(f"[CLIENT] Araç çalıştırıldı. {len(rows)} satırlık sürüş profili sunucuya aktarılıyor...")

    async with websockets.connect(uri) as websocket:
        for row in rows:
            timestamp, current_a = row

            payload = {
                "timestamp": timestamp,
                "current_a": current_a
            }

            # Veriyi sunucuya gönder
            await websocket.send(json.dumps(payload))

            # [DÜZELTME BURADA] receive() yerine recv() kullanıyoruz
            response_data = await websocket.recv()
            response = json.loads(response_data)

            # Dashboard Çıktısı
            t_str = f"t={response['timestamp']:<6.1f}s"
            temp_str = f"T_core={response['predicted_core_temp_k']} K"
            status = response['status']
            alert = response.get('alert', '')

            if status == "NORMAL":
                print(f"[🟢] {t_str} | I={current_a:<6.1f} A | {temp_str} | Durum: {status}")
            elif status == "CRITICAL":
                print(f"[🟡] {t_str} | I={current_a:<6.1f} A | {temp_str} | Durum: {status} | {alert}")
            else:
                print(f"[🔴] {t_str} | I={current_a:<6.1f} A | {temp_str} | Durum: {status} | {alert}")

            time.sleep(0.1)


if __name__ == "__main__":
    asyncio.run(simulate_car_telemetry())